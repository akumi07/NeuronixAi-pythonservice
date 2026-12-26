import os
import subprocess
import sys


def test_settings_can_come_from_a_mounted_file(tmp_path):
    """Hosting platforms can provide all secrets as one file. A new process, because the path is read at the start."""
    file = tmp_path / "ai.env"
    file.write_text("INTERNAL_TOKEN=from-the-file\n")
    env = {key: value for key, value in os.environ.items() if key != "INTERNAL_TOKEN"}
    code = "from app.config import Settings; print(Settings().internal_token.get_secret_value())"
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env | {"ENV_FILE": str(file)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "from-the-file"
