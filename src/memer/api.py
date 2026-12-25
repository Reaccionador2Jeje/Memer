"""FastAPI application exposing the Memer Core HTTP API."""

from uuid import uuid4
import os

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from memer import __version__
from memer.config import Settings
from memer.providers import MockProvider, NativeMemerProvider, OllamaProvider
from memer.schemas import ChatRequest, ChatResponse, HealthResponse, ImageRequest
from memer.security import RuntimeSecurity

settings = Settings.from_env()
security = RuntimeSecurity(
    settings.api_keys,
    require_api_key=settings.require_api_key,
    max_concurrent_generations=settings.max_concurrent_generations,
)


def build_provider():
    if settings.provider == "mock":
        return MockProvider(model_name=settings.model_name)
    if settings.provider == "native":
        return NativeMemerProvider(
            model_name=settings.model_name,
            checkpoint_path=settings.native_checkpoint_path,
            max_new_tokens=settings.native_max_new_tokens,
            temperature=settings.native_temperature,
            seed=settings.native_seed,
        )
    if settings.provider == "ollama":
        return OllamaProvider(
            model_name=settings.model_name,
            base_url=settings.ollama_base_url,
            timeout=settings.request_timeout,
        )
    raise RuntimeError(
        f"Unsupported provider '{settings.provider}'. "
        "Available providers: mock, native, ollama."
    )


try:
    provider = build_provider()
except (RuntimeError, ValueError) as exc:
    provider = None
    provider_error = str(exc)
else:
    provider_error = None

runtime_config_error = (
    "Production runtime requires at least one MEMER_API_KEYS entry"
    if settings.require_api_key and not settings.api_keys
    else None
)

app = FastAPI(
    title="Memer API",
    description=(
        "AtDev's experimental AI service. Supports a development mock, "
        "the native experimental Transformer, and locally hosted models through Ollama."
    ),
    version=__version__,
)

# Browser clients can connect when the operator explicitly allows their origin.
_cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "MEMER_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    if runtime_config_error:
        raise HTTPException(status_code=503, detail=runtime_config_error)
    if provider is None:
        raise HTTPException(status_code=503, detail=provider_error)
    return HealthResponse(
        status="ok",
        service="memer-core",
        version=__version__,
        provider=provider.name,
        model=provider.model_name,
    )


@app.post("/v1/chat/completions", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    authorization: str | None = Header(default=None),
) -> ChatResponse:
    if runtime_config_error:
        raise HTTPException(status_code=503, detail=runtime_config_error)
    if not security.is_authorized(authorization):
        raise HTTPException(
            status_code=401,
            detail="A valid Memer API key is required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if provider is None:
        raise HTTPException(status_code=503, detail=provider_error)
    input_size = sum(len(message.content) for message in request.messages)
    if input_size > settings.max_input_chars:
        raise HTTPException(
            status_code=413,
            detail=f"Request exceeds the {settings.max_input_chars}-character input limit",
        )
    if request.model and request.model != provider.model_name:
        raise HTTPException(
            status_code=400,
            detail=f"Configured model is '{provider.model_name}'. Model switching is not available yet.",
        )
    if not security.acquire_generation_slot():
        raise HTTPException(
            status_code=429,
            detail="Memer runtime is at capacity; retry shortly",
            headers={"Retry-After": "2"},
        )

    try:
        try:
            content = provider.generate(request.messages)
        except Exception as exc:
            # Keep internal exception details out of public API responses.
            raise HTTPException(status_code=502, detail="Model provider failed") from exc
    finally:
        security.release_generation_slot()

    return ChatResponse(
        id=f"memer-{uuid4().hex}",
        model=request.model or provider.model_name,
        provider=provider.name,
        content=content,
    )


# Optional independent image runtime. The text provider continues to work when
# no vision checkpoint is configured or the optional dependencies are absent.
vision_path = os.getenv("MEMER_IMAGE_CHECKPOINT", "").strip()
vision_name = os.getenv("MEMER_IMAGE_MODEL_NAME", "memer-vision").strip()
vision_runtime = None
if vision_path:
    try:
        from memer.vision.checkpoint import load as load_vision
        vision_runtime = load_vision(vision_path)[:2]
    except (ImportError, OSError, ValueError):
        vision_runtime = None


def image_authorize(authorization):
    if runtime_config_error:
        raise HTTPException(status_code=503, detail=runtime_config_error)
    if not security.is_authorized(authorization):
        raise HTTPException(status_code=401, detail="A valid Memer API key is required",
                            headers={"WWW-Authenticate": "Bearer"})
    if vision_runtime is None:
        raise HTTPException(status_code=503, detail="Configure a valid MEMER_IMAGE_CHECKPOINT and install the vision extra")


@app.get("/v1/images/models")
def image_models(authorization: str | None = Header(default=None)):
    image_authorize(authorization)
    model, encoder = vision_runtime
    return {"data": [{"id": vision_name, "kind": "native_diffusion",
                      "resolution": model.cfg.resolution, "parameters": model.cfg.parameter_count,
                      "caption_vocabulary": encoder.vocab}]}


@app.post("/v1/images/generations")
def generate_image(request: ImageRequest, authorization: str | None = Header(default=None)):
    import base64
    import io
    import time

    image_authorize(authorization)
    model, encoder = vision_runtime
    if request.model and request.model != vision_name:
        raise HTTPException(status_code=400, detail="Requested image model is not configured")
    condition = encoder.encode([request.prompt])
    if not condition.any():
        raise HTTPException(status_code=400, detail="Prompt contains no trained vocabulary tokens")
    if not security.acquire_generation_slot():
        raise HTTPException(status_code=429, detail="Memer runtime is at capacity",
                            headers={"Retry-After": "2"})
    try:
        from memer.vision.cli import image_from_array
        result = model.sample(condition, steps=request.steps,
                              guidance=request.guidance, seed=request.seed)[0]
        buf = io.BytesIO()
        image_from_array(result).save(buf, format="PNG")
        payload = base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Image generation failed") from exc
    finally:
        security.release_generation_slot()
    return {"created": int(time.time()), "model": vision_name,
            "width": model.cfg.resolution, "height": model.cfg.resolution,
            "data": [{"b64_json": payload}],
            "unknown_caption_tokens": encoder.unknown(request.prompt)}


# Auxiliary tools share the Core authentication and concurrency limits.
from pydantic import BaseModel, Field
from memer import capabilities

class CapabilityRequest(BaseModel):
    query: str = Field(default="", max_length=12000)
    language: str = Field(default="es", max_length=32)
    filename: str = Field(default="", max_length=255)
    payload: str = Field(default="", max_length=11184820)

@app.post("/v1/tools/{tool}")
def auxiliary_tool(tool: str, request: CapabilityRequest,
                   authorization: str | None = Header(default=None)):
    if runtime_config_error:
        raise HTTPException(503, runtime_config_error)
    if not security.is_authorized(authorization):
        raise HTTPException(401, "A valid Memer API key is required")
    handlers = {
        "search": lambda: capabilities.search(request.query, request.language),
        "document": lambda: capabilities.document(request.filename, request.payload),
        "image-info": lambda: capabilities.image_info(request.payload),
        "coding-handoff": lambda: capabilities.coding_handoff(request.query, request.language),
    }
    if tool not in handlers:
        raise HTTPException(404, "Unknown tool")
    if not security.acquire_generation_slot():
        raise HTTPException(429, "Runtime at capacity")
    try:
        return handlers[tool]()
    except ValueError as exc:
        raise HTTPException(400, "Invalid tool input") from exc
    except ImportError as exc:
        raise HTTPException(503, "Optional tool dependency missing") from exc
    except Exception as exc:
        raise HTTPException(502, "Tool failed") from exc
    finally:
        security.release_generation_slot()
