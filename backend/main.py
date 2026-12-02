import uvicorn
from config import settings
from fastapi import FastAPI
from langraph.endpoint import router as agents_router

app = FastAPI(title=settings.PROJECT_NAME, version=settings.VERSION, openapi_url="/openapi.json")
app.include_router(agents_router, tags=["agents"])


@app.get("/health")
async def health():
    return {"status": "ok", "version": settings.VERSION}


if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=True)
