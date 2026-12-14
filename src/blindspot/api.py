import asyncio
from contextlib import asynccontextmanager, suppress
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from fastapi import Depends, FastAPI, Form, Header, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .access import authenticate, check_owner
from .agent_models import apply_profile, available_profiles, repeat_budget, set_confirmation_limit
from .inspection import inspect_inputs
from .storage import StudyError, StudyStore, digest

WEB = Path(__file__).with_name("web")


def command_headers(idempotency_key: str = Header(), if_match: str = Header()):
    if not idempotency_key.strip() or len(idempotency_key) > 256:
        raise StudyError(422, "invalid_key", "Нужен ключ команды длиной до 256 символов.", "Idempotency-Key")
    if not if_match.isascii() or not if_match.isdigit() or len(if_match) > 18:
        raise StudyError(422, "invalid_revision", "Укажите номер ревизии.", "If-Match")
    return idempotency_key, int(if_match)


def create_app(directory: Path) -> FastAPI:
    store = StudyStore(directory)
    local = os.environ.get("BLINDSPOT_ACCESS_MODE") == "local"
    accounts = Path(os.environ.get("BLINDSPOT_ACCOUNTS", "/run/blindspot/accounts"))
    profiles = Path(os.environ.get("BLINDSPOT_PROFILES", "/run/blindspot/models"))

    def authorize_study(request: Request):
        study = request.path_params.get("study_id")
        if study is not None:
            check_owner(store, study, request.state.username)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from .baseline import expire, fail
        from .confirmation import interrupt
        from . import search_queue
        if not local and not accounts.is_dir():
            raise RuntimeError("Отсутствует каталог учётных записей BlindSpot.")
        store.initialize()
        with store.connection(write=True) as db:
            interrupt(db)
            search_queue.interrupt(db, "Контроллер перезапущен.")
            for row in db.execute("SELECT research_id,id FROM experiment WHERE status='выполняется'").fetchall():
                fail(db, *row, "Контроллер перезапущен во время базового расчёта.")
        async def watch_deadlines():
            while True:
                await asyncio.sleep(1)
                with store.connection() as db:
                    expire(db)
                    search_queue.expire(db)
        watch = asyncio.create_task(watch_deadlines())
        try:
            yield
        finally:
            watch.cancel()
            with suppress(asyncio.CancelledError):
                await watch

    api = FastAPI(title="BlindSpot", lifespan=lifespan, docs_url=None, redoc_url=None,
                  openapi_url=None, dependencies=[Depends(authorize_study)])

    @api.middleware("http")
    async def authenticate_request(request: Request, call_next):
        if request.url.path == "/healthz":
            return Response(status_code=204)
        username = None
        if not local:
            username = authenticate(request.headers.get("authorization", ""), accounts)
            if username is None:
                return JSONResponse(status_code=401, content={"message": "Требуется вход в BlindSpot."},
                                    headers={"WWW-Authenticate": 'Basic realm="BlindSpot"',
                                             "Cache-Control": "no-store"})
        request.state.username = username
        response = await call_next(request)
        response.headers["Cache-Control"] = "private, no-store"
        return response

    api.mount("/static", StaticFiles(directory=WEB), name="static")

    @api.exception_handler(StudyError)
    async def study_error(request: Request, error: StudyError):
        return JSONResponse(status_code=error.status, content=error.body)

    @api.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, error: RequestValidationError):
        field = ".".join(str(v) for v in error.errors()[0]["loc"][1:])
        return JSONResponse(status_code=422, content={
            "code": "invalid_input", "message": "Обязательное поле пропущено или имеет неверный тип.",
            "field": field,
        })

    @api.exception_handler(sqlite3.Error)
    @api.exception_handler(OSError)
    async def storage_error(request: Request, error: Exception):
        return JSONResponse(status_code=503, content={
            "code": "storage_unavailable", "message": "Хранилище временно недоступно.",
        })

    @api.get("/", include_in_schema=False)
    def home():
        return FileResponse(WEB / "index.html")

    @api.get("/agent-models")
    def agent_models():
        return {"items": available_profiles(profiles)}

    @api.get("/studies")
    def studies(request: Request):
        return {"items": store.list_studies(request.state.username)}

    @api.get("/studies/{study_id}")
    def detail(study_id: str):
        result = store.detail(study_id)
        if result.get("can_repeat") and result.get("agent_model"):
            from .confirmation import load_policy
            offer = repeat_budget(load_policy(store.versions / study_id), profiles)
            if offer:
                result["repeat_budget"] = offer
        return result

    @api.post("/studies", status_code=201)
    def create(request: Request, model: UploadFile, data: UploadFile, passport: UploadFile, policy: UploadFile,
               methods: UploadFile, agent_profile: str = Form(""), expand_search: bool = Form(False),
               confirmation_limit: int | None = Form(None, ge=1, le=20), headers=Depends(command_headers)):
        key, revision = headers
        if revision != 0:
            raise StudyError(409, "stale_revision", "Для нового исследования нужна ревизия 0.")
        suffix = Path(data.filename or "").suffix.lower()
        if suffix not in (".csv", ".parquet"):
            raise StudyError(422, "data_format", "Выберите таблицу CSV или Parquet.", "data")
        files = {"model.onnx": model, f"data{suffix}": data, "passport.json": passport,
                 "policy.json": policy, "methods.json": methods}
        with TemporaryDirectory(dir=store.directory) as temporary:
            inputs = Path(temporary) / "inputs"
            inputs.mkdir()
            hashes = {}
            for name, upload in files.items():
                checksum = hashlib.sha256()
                with (inputs / name).open("wb") as target:
                    while chunk := upload.file.read(1024 * 1024):
                        target.write(chunk)
                        checksum.update(chunk)
                hashes[name] = checksum.hexdigest()
            if agent_profile:
                apply_profile(inputs / "policy.json", profiles, agent_profile, expand_search=expand_search)
            if confirmation_limit is not None:
                set_confirmation_limit(inputs / "policy.json", confirmation_limit)
            if agent_profile or confirmation_limit is not None:
                hashes["policy.json"] = digest(inputs / "policy.json")
            return store.create(inputs, hashes, key, owner=request.state.username)

    @api.post("/studies/{study_id}/validate")
    def validate(study_id: str, headers=Depends(command_headers)):
        key, revision = headers
        return store.validate(study_id, revision, key, inspect_inputs)

    @api.post("/studies/{study_id}/prepare")
    def prepare(study_id: str, headers=Depends(command_headers)):
        from .versions import prepare_version
        key, revision = headers
        return prepare_version(store, study_id, revision, key)

    @api.post("/studies/{study_id}/repeat", status_code=201)
    def repeat(study_id: str, budget_profile: str = Form(""),
               confirmation_limit: int | None = Form(None, ge=1, le=20), headers=Depends(command_headers)):
        from .versions import repeat_study
        key, revision = headers
        return repeat_study(store, study_id, revision, key, profiles=profiles, budget_profile=budget_profile,
                            confirmation_limit=confirmation_limit)

    @api.post("/studies/{study_id}/start", status_code=202)
    def start(study_id: str, headers=Depends(command_headers)):
        from .baseline import start
        key, revision = headers
        return start(store, study_id, revision, key)

    @api.post("/studies/{study_id}/search", status_code=202)
    def queue_search(study_id: str, headers=Depends(command_headers)):
        from .search_queue import enqueue
        key, revision = headers
        return enqueue(store, study_id, revision, key)

    @api.post("/studies/{study_id}/stop", status_code=202)
    def stop_study(study_id: str, headers=Depends(command_headers)):
        from .search_queue import stop
        key, revision = headers
        return stop(store, study_id, revision, key)

    @api.post("/studies/{study_id}/freeze")
    def freeze_plan(study_id: str, headers=Depends(command_headers)):
        from .confirmation import freeze
        key, revision = headers
        return freeze(store, study_id, revision, key)

    @api.post("/studies/{study_id}/confirm")
    def confirm_plan(study_id: str, headers=Depends(command_headers)):
        from .confirmation import confirm
        key, revision = headers
        return confirm(store, study_id, revision, key)

    @api.get("/studies/{study_id}/exports/o1", response_class=HTMLResponse)
    def conclusion(study_id: str):
        from .conclusion import conclusion_html
        return conclusion_html(store.detail(study_id))

    @api.get("/studies/{study_id}/exports/o2")
    def export_journal(study_id: str):
        from .exports import journal
        data = json.dumps(journal(store, study_id), ensure_ascii=False, indent=2).encode()
        return Response(data, media_type="application/json", headers={
            "Content-Disposition": 'attachment; filename="blindspot-o2.json"',
            "X-Content-SHA256": hashlib.sha256(data).hexdigest(),
        })

    @api.get("/studies/{study_id}/exports/o3")
    def export_package(study_id: str):
        from .exports import package
        data = package(store, study_id)
        return Response(data, media_type="application/zip", headers={
            "Content-Disposition": 'attachment; filename="blindspot-o3.zip"',
            "X-Content-SHA256": hashlib.sha256(data).hexdigest(),
        })

    @api.get("/studies/{study_id}/predictions")
    def predictions(study_id: str):
        from .baseline import predictions
        return FileResponse(predictions(store, study_id), filename="predictions.parquet")

    return api


app = create_app(Path(os.environ.get("BLINDSPOT_DATA", "data")))
