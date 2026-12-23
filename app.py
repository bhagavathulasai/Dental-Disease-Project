import os

import uvicorn
from api_app.main import app

if __name__ == "__main__":
    # Behind a hosting proxy (Hugging Face, Render, ...) every request arrives from the
    # proxy's address. TRUST_PROXY_HEADERS=1 makes uvicorn use X-Forwarded-For instead,
    # so rate limits apply per visitor. Leave it off when the app is reachable directly,
    # otherwise clients could fake the header to dodge the limits.
    trust_proxy = os.getenv("TRUST_PROXY_HEADERS", "0") == "1"
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("FASTAPI_RELOAD", "0") == "1",
        proxy_headers=trust_proxy,
        forwarded_allow_ips="*" if trust_proxy else None,
    )
