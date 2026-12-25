"""Run the isolated 2.0 gateway. Do not fork an initialized Metal process."""

import uvicorn

from app.main import app

if __name__ == "__main__":
    settings = app.state.settings
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        workers=1,
        ws_max_size=1 << 20,
        ws_max_queue=8,
        access_log=False,
    )
