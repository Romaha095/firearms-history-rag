import re
from urllib.parse import quote, urlsplit

import httpx


class ApiError(Exception):
    pass


def normalize_url(value):
    value = value.strip().rstrip("/")
    parsed = urlsplit(value)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Enter a valid HTTP or HTTPS API URL without credentials, query, or fragment.")
    return value


def request_json(base_url, method, path, body=None, timeout=600):
    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            response = client.request(method, base_url + path, json=body)
            response.raise_for_status()
            return response.json()
    except httpx.TimeoutException as error:
        raise ApiError("The request timed out. The models may still be processing; check the server jobs.") from error
    except httpx.HTTPStatusError as error:
        try:
            detail = error.response.json().get("detail", "Server error")
        except (ValueError, AttributeError):
            detail = "Server error"
        raise ApiError(f"Server returned HTTP {error.response.status_code}: {detail}") from error
    except httpx.HTTPError as error:
        raise ApiError("Cannot reach the server. Check the SSH tunnel and running services.") from error
    except ValueError as error:
        raise ApiError("The server returned an invalid response.") from error


def pdf_url(base_url, document_id, page):
    if not isinstance(document_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", document_id) or type(page) is not int or page < 1:
        raise ValueError("Invalid PDF reference")
    return f"{base_url}/documents/{quote(document_id, safe='')}/pdf#page={page}"
