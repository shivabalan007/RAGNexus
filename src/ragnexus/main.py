"""Entry point to FastAPI initializes application using configuration settings, attaches middleware, registers router"""
from fastapi import FastAPI

from ragnexus.api.v1.router import api_router
from ragnexus.api.exception_handlers import register_exception_handlers
from ragnexus.config import settings
from ragnexus.lifespan import lifespan
from ragnexus.observability.middleware import RequestContextMiddleware


app = FastAPI(
    title=settings.APP_NAME,
    description="Production-oriented Retrieval Augmented Generation API",
    version=settings.APP_VERSION,
    lifespan=lifespan,
    debug=settings.DEBUG,
)  # Creates FASTAPI application object

app.add_middleware(RequestContextMiddleware)

app.include_router(
    api_router,
    prefix=settings.API_V1_PREFIX,
)

register_exception_handlers(app)


@app.get("/")
async def root():
    return {
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "running",
        "docs": "/docs",
    }


"""
It creates the FastAPI application and configures the application-wide components:
- Loads application settings.
- Registers the lifespan handler for startup and shutdown.
- Adds request-context middleware.
- Includes the main API router.
- Registers exception handlers.
- Exposes the root endpoint.
"""