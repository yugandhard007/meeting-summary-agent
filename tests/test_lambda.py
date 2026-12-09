import base64
import os
import sys
import types

os.environ.setdefault("OUTPUT_BUCKET", "test-bucket")
sys.modules.setdefault("boto3", types.SimpleNamespace(client=lambda *a, **k: None))
import lambda_function as lf  # noqa: E402

def test_multipart_upload_strips_the_wrapper():
    boundary = "XyZ"
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"m.txt\"\r\n"
            f"Content-Type: text/plain\r\n\r\nMeera: hello\r\n--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"question\"\r\n\r\nwho spoke?\r\n--{boundary}--\r\n").encode()
    ev = {"headers": {"Content-Type": f"multipart/form-data; boundary={boundary}"},
          "body": base64.b64encode(body).decode(), "isBase64Encoded": True}
    text, q = lf.read_body(ev)
    assert text.strip() == "Meera: hello" and q == "who spoke?"
    assert "Content-Disposition" not in text

def test_json_and_plain_bodies():
    assert lf.read_body({"headers": {"content-type": "application/json"}, "body": '{"transcript": "A: hi"}'}) == ("A: hi", None)
    assert lf.read_body({"headers": {}, "body": "A: hi"}) == ("A: hi", None)

def test_empty_body_is_400():
    assert lf.lambda_handler({"headers": {}, "body": ""}, None)["statusCode"] == 400
