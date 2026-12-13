"""Entry point. Run from the project root:  python app.py

Deployment settings (all optional, read from the environment):
  PORT                 port to listen on (Cloud Run sets this); falls back to GRADIO_SERVER_PORT, then 7860 (what Hugging Face Spaces uses)
  GRADIO_SERVER_NAME   interface to bind (default 127.0.0.1; the Docker image uses 0.0.0.0)
  APP_USERNAME / APP_PASSWORD   enable a login screen for the whole app
  REQUIRE_LOGIN=true   refuse to start unless APP_USERNAME and APP_PASSWORD are set
  GRADIO_SHARE=true    create a PUBLIC gradio.live link (off by default)
"""
import os

from core.ui import build_demo


def _login():
    user = os.getenv("APP_USERNAME", "")
    password = os.getenv("APP_PASSWORD", "")
    if user and password:
        return (user, password)
    if os.getenv("REQUIRE_LOGIN", "false").lower() == "true":
        raise SystemExit(
            "REQUIRE_LOGIN is true but APP_USERNAME / APP_PASSWORD are not set; refusing to start without a login."
        )
    return None


def main() -> None:
    demo = build_demo()
    demo.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("PORT") or os.getenv("GRADIO_SERVER_PORT") or "7860"),
        auth=_login(),
        # share=True creates a PUBLIC link; only enable it deliberately (GRADIO_SHARE=true).
        share=os.getenv("GRADIO_SHARE", "false").lower() == "true",
    )


if __name__ == "__main__":
    main()
