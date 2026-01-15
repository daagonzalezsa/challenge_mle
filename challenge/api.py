import fastapi
from pydantic import BaseModel, Field, validator
from typing import List
import pandas as pd
from .model import DelayModel

app = fastapi.FastAPI()
model = DelayModel()

class FlightData(BaseModel):
    OPERA: str
    TIPOVUELO: str
    MES: int = Field(..., ge=1, le=12) 
    
    @validator("TIPOVUELO")
    def validate_tipo_vuelo(cls, v):
        if v not in ["N", "I"]:
            raise ValueError("TIPOVUELO must be 'N' or 'I'")
        return v
    
class PredictRequest(BaseModel):
    flights: List[FlightData]
    
@app.get("/")
async def root():

    return {"message": "Delay Model API is running. Go to /docs for testing."}

@app.exception_handler(fastapi.exceptions.RequestValidationError)
async def validation_exception_handler(request: fastapi.Request, exc: fastapi.exceptions.RequestValidationError):
    return fastapi.responses.JSONResponse(
        status_code=fastapi.status.HTTP_400_BAD_REQUEST,
        content={"detail": exc.errors()},
    )
    
@app.get("/health", status_code=200)
async def get_health() -> dict:
    return {
        "status": "OK"
    }

@app.post("/predict", status_code=200)
async def post_predict(request: PredictRequest) -> dict:
    try:
        data = pd.DataFrame([f.dict() for f in request.flights])\
            .rename(
                columns=lambda x: x.replace('-', '_')
            )
        features = model.preprocess(data)
        predictions = model.predict(features)
            
        return {"predict" : predictions}
    except Exception as e:
        raise fastapi.HTTPException(status_code=400, detail=str(e))
    