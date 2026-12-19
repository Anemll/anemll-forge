"""Check built distribution bundles for the Anemll Forge one-tap Gmail configuration."""
import argparse
from pathlib import Path
import plistlib
import re


def check(app: Path) -> str:
    path = app / "Contents" / "Info.plist" if (app / "Contents").is_dir() else app / "Info.plist"
    with path.open("rb") as source:
        info = plistlib.load(source)
    if info.get("CFBundleIdentifier") != "com.anemll.forge":
        raise ValueError(f"{app.name} has the wrong bundle ID")
    client = info.get("GMAIL_OAUTH_CLIENT_ID", "")
    if not re.fullmatch(r"259185340449-[a-zA-Z0-9-]+\.apps\.googleusercontent\.com", client):
        raise ValueError(f"{app.name} needs the Forge Google iOS client ID. Check LocalSecrets.xcconfig and rebuild.")
    if info.get("GMAIL_OAUTH_CLIENT_SECRET"):
        raise ValueError(f"{app.name} should not bundle an OAuth secret")
    return client


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apps", type=Path, nargs="+", help="paths to built .app packages")
    args = parser.parse_args()
    try:
        clients = {check(app) for app in args.apps}
    except (OSError, ValueError, plistlib.InvalidFileException) as error:
        parser.error(str(error))
    if len(clients) != 1:
        parser.error("The submitted builds must use the same reviewed Forge client under the current configuration.")
    print(f"PASS Forge Gmail bundle settings for {len(args.apps)} app(s). Confirm the client in Cloud Console before submission.")


if __name__ == "__main__":
    main()
