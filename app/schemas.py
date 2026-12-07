from pydantic import BaseModel, Field


class ConcreteInput(BaseModel):
    cement: float = Field(ge=102, le=540)
    blast_furnace_slag: float = Field(ge=0, le=359.4)
    fly_ash: float = Field(ge=0, le=200.1)
    water: float = Field(ge=121.75, le=247)
    superplasticizer: float = Field(ge=0, le=32.2)
    coarse_aggregate: float = Field(ge=801, le=1145)
    fine_aggregate: float = Field(ge=594, le=992.6)
    age: float = Field(ge=1, le=365)


class PredictionResponse(BaseModel):
    predicted_compressive_strength_mpa: float
    unit: str = "MPa"