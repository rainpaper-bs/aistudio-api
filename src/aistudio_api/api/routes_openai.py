"""OpenAI-compatible API routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from aistudio_api.application.api_service import handle_chat, handle_image_edit, handle_image_generation
from aistudio_api.api.response_models import (
    ImageGenerationResponse,
    ModelCardResponse,
    ModelListResponse,
    OpenAIChatCompletionResponse,
)
from aistudio_api.infrastructure.gateway.client import AIStudioClient

from .dependencies import get_client
from .schemas import ChatRequest, ImageRequest

router = APIRouter()

# 模型列表（2026-12-26 依据 Gemini API 官方定价页 / AI Studio 免费档核对）
# 仅启用免费账户可用的对话类模型；付费专用、已弃用模型以注释保留
MODELS = [
    # Gemma 4 系列（开源，免费）
    {"id": "gemma-4-31b-it", "object": "model", "created": 1700000000, "owned_by": "google"},
    {"id": "gemma-4-26b-a4b-it", "object": "model", "created": 1700000000, "owned_by": "google"},

    # Gemini 4 系列（免费）
    {"id": "gemini-helium", "object": "model", "created": 1700000000, "owned_by": "google"},       # 2026-12-18 GA，Hydrogen 继任者
    {"id": "gemini-4-hydrogen", "object": "model", "created": 1700000000, "owned_by": "google"},  # 2026-11-12 GA
    # 付费专用，免费账户不可用
    # {"id": "gemini-4-neon", "object": "model", "created": 1700000000, "owned_by": "google"},
    # {"id": "gemini-4-carbon", "object": "model", "created": 1700000000, "owned_by": "google"},
    # {"id": "gemini-4-argon", "object": "model", "created": 1700000000, "owned_by": "google"},    # 2026-12-15 退役，请求转至 Carbon

    # Gemini 3 系列（免费）
    {"id": "gemini-3.8-flash", "object": "model", "created": 1700000000, "owned_by": "google"},
    {"id": "gemini-3.6-flash", "object": "model", "created": 1700000000, "owned_by": "google"},    # 3.5 Flash 已弃用，请求路由至此
    {"id": "gemini-3.5-flash-lite", "object": "model", "created": 1700000000, "owned_by": "google"},
    {"id": "gemini-3.1-flash-lite", "object": "model", "created": 1700000000, "owned_by": "google"},
    {"id": "gemini-3-flash-preview", "object": "model", "created": 1700000000, "owned_by": "google"},
    # 已弃用（请求被官方路由到新模型）
    # {"id": "gemini-3.7-flash", "object": "model", "created": 1700000000, "owned_by": "google"},  # 2026-10-08 起路由至 gemini-3.8-flash
    # {"id": "gemini-3.5-flash", "object": "model", "created": 1700000000, "owned_by": "google"},  # 2026-10-08 起路由至 gemini-3.6-flash
    # 付费专用
    # {"id": "gemini-3.1-pro-preview", "object": "model", "created": 1700000000, "owned_by": "google"},

    # Latest 别名（免费）
    {"id": "gemini-flash-latest", "object": "model", "created": 1700000000, "owned_by": "google"},
    {"id": "gemini-flash-lite-latest", "object": "model", "created": 1700000000, "owned_by": "google"},
    # {"id": "gemini-pro-latest", "object": "model", "created": 1700000000, "owned_by": "google"}, # 指向付费 Pro，免费账户不可用

    # 音频 / 实时 / TTS 系列（免费，但用于 Live API / TTS，本代理的聊天接口不适用，仅登记）
    # {"id": "gemini-3.8-live", "object": "model", "created": 1700000000, "owned_by": "google"},
    # {"id": "gemini-3.8-live-extended-thinking", "object": "model", "created": 1700000000, "owned_by": "google"},
    # {"id": "gemini-3.8-flash-tts", "object": "model", "created": 1700000000, "owned_by": "google"},
    # {"id": "gemini-3.8-flash-lite-tts", "object": "model", "created": 1700000000, "owned_by": "google"},
    # {"id": "gemini-3.5-live-translate-preview", "object": "model", "created": 1700000000, "owned_by": "google"},
    # {"id": "gemini-3.5-transcribe", "object": "model", "created": 1700000000, "owned_by": "google"},
    # {"id": "gemini-3.5-transcribe-live", "object": "model", "created": 1700000000, "owned_by": "google"},
    # 旧版音频模型（仍免费，官方建议迁移到 3.8 系列）
    # {"id": "gemini-3.1-flash-live-preview", "object": "model", "created": 1700000000, "owned_by": "google"},
    # {"id": "gemini-3.1-flash-tts-preview", "object": "model", "created": 1700000000, "owned_by": "google"},

    # 生图模型（Nano Banana 系列，均为付费专用，免费账户不可用）
    # {"id": "gemini-nano-banana-2.1", "object": "model", "created": 1700000000, "owned_by": "google"},
    # {"id": "gemini-3.1-flash-image", "object": "model", "created": 1700000000, "owned_by": "google"},
    # {"id": "gemini-3.1-flash-lite-image", "object": "model", "created": 1700000000, "owned_by": "google"},
    # {"id": "gemini-3-pro-image", "object": "model", "created": 1700000000, "owned_by": "google"},

    # 其他付费 / 未启用
    # Gemini Omni Flash 视频（gemini-omni-1.1-flash）、Veo、Lyria 3.5、Genie 4、Gemini Deep Research（deep-research-*-04-2026）、Imagen 4（已关停）等均为付费或已下线
    # Gemini 2.5 系列（2.5 Pro / 2.5 Flash 2026-11-02 弃用，2.5 Flash-Lite 仅限老用户）、Gemini 2.0 系列（已关停）
]
MODELS = [ModelCardResponse(**model) for model in MODELS]

MODEL_IDS = {m.id for m in MODELS}


@router.get("/v1/models", response_model=ModelListResponse)
async def list_models():
    return ModelListResponse(data=MODELS)


@router.get("/v1/models/{model_id:path}", response_model=ModelCardResponse)
async def get_model(model_id: str):
    for m in MODELS:
        if m.id == model_id:
            return m
    raise HTTPException(status_code=404, detail={"message": f"Model '{model_id}' not found", "type": "invalid_request_error"})


@router.post("/v1/chat/completions", response_model=OpenAIChatCompletionResponse)
async def chat_completions(req: ChatRequest, client: AIStudioClient = Depends(get_client)):
    return await handle_chat(req, client)


@router.post("/v1/images/generations", response_model=ImageGenerationResponse)
async def image_generations(req: ImageRequest, client: AIStudioClient = Depends(get_client)):
    return await handle_image_generation(req, client)


@router.post("/v1/images/edits", response_model=ImageGenerationResponse)
async def image_edits(
    prompt: str = Form(...),
    image: list[UploadFile] | None = File(None),
    mask: UploadFile | None = File(None),
    model: str = Form("gemini-3.1-flash-image-preview"),
    n: int = Form(1),
    size: str = Form("1024x1024"),
    client: AIStudioClient = Depends(get_client),
):
    return await handle_image_edit(
        prompt=prompt,
        image_files=image or [],
        mask_file=mask,
        model=model,
        n=n,
        size=size,
        client=client,
    )
