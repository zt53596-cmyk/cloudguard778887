from fastapi import APIRouter, HTTPException, Request

from app.schemas import PredictRequest, PredictResponse

router = APIRouter(tags=["prediction"])


@router.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request):
    service = request.app.state.model_service
    if not service.is_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded. Check MODEL_PATH.")
    return service.predict(payload.model_dump())
