from fastapi import APIRouter, Request

from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(request: Request):
    """Used by Docker / hosting platforms to check the server is alive."""
    service = request.app.state.model_service
    return HealthResponse(
        status="ok",
        model_loaded=service.is_loaded,
        model_version=service.model_version,
    )
