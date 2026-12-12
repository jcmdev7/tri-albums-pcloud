"""Autorisation pCloud OAuth 2.0 — à lancer UNE SEULE FOIS sur votre Mac.

Prérequis :
  1. Créer une application sur https://docs.pcloud.com/my_apps/ (region Europe).
  2. Dans les réglages de l'app, ajouter l'URL de redirection : http://localhost:65432/
     (pCloud peut demander de se reconnecter pour l'enregistrer.)

Utilisation :
  python scripts/pcloud_auth.py --client-id XXX --client-secret YYY

Le script ouvre votre navigateur, vous vous connectez, autorisez, puis le jeton
d'accès s'affiche dans le terminal : copiez-le dans le secret GitHub PCLOUD_TOKEN.
"""

from __future__ import annotations

import argparse
import http.server
import socketserver
import threading
import urllib.parse
import webbrowser

import requests

HOST_EU = "https://eapi.pcloud.com"
HOST_US = "https://api.pcloud.com"
PORT = 65432
REDIRECT_URI = f"http://localhost:{PORT}/"

_result: dict[str, str] = {}


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 (API http.server)
        query = urllib.parse.urlparse(self.path).query
        params = urllib.parse.parse_qs(query)
        _result.update({k: v[0] for k, v in params.items()})
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"<h1>Autorisation re\xc3\xa7ue. Vous pouvez fermer cet onglet.</h1>")

    def log_message(self, *_args) -> None:  # silence
        return


def main() -> int:
    parser = argparse.ArgumentParser(description="Autorisation pCloud OAuth 2.0")
    parser.add_argument("--client-id", required=True)
    parser.add_argument("--client-secret", required=True)
    parser.add_argument("--region", choices=["eu", "us"], default="eu")
    args = parser.parse_args()

    host = HOST_EU if args.region == "eu" else HOST_US
    auth_url = (
        f"{host}/oauth2/authorize?client_id={args.client_id}"
        f"&response_type=code&redirect_uri={urllib.parse.quote(REDIRECT_URI)}"
    )
    print("Ouverture du navigateur… si rien ne s'ouvre, visitez :\n", auth_url)
    threading.Thread(target=lambda: webbrowser.open(auth_url), daemon=True).start()

    with socketserver.TCPServer(("", PORT), _Handler) as server:
        server.timeout = 300
        while "code" not in _result and "access_token" not in _result:
            server.handle_request()

    if "access_token" in _result:  # flux implicite éventuel
        token = _result["access_token"]
    else:
        response = requests.get(
            f"{host}/oauth2_token",
            params={
                "client_id": args.client_id,
                "client_secret": args.client_secret,
                "code": _result["code"],
            },
            timeout=60,
        )
        payload = response.json()
        if payload.get("result", 0) != 0:
            print("Échec :", payload)
            return 1
        token = payload["access_token"]

    print("\n=== Votre jeton pCloud (secret GitHub PCLOUD_TOKEN) ===\n")
    print(token)
    print("\nConservez-le : il n'est affiché qu'une seule fois ici.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
