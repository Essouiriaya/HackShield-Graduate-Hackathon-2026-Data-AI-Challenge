
from fastapi import FastAPI

app = FastAPI(
    title="VeriClaim API",
    description="Automated automobile insurance claim analysis",
    version="1.0.0"
)


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "service": "VeriClaim API"
    }
