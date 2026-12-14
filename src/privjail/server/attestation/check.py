"""check.py -- verifier-side: check a TDX quote (v4) with go-tdx-guest's
`check` tool (v0.3.1) against the key server's expected values.

check_quote() runs `check` once, with the quote on stdin and these flags:
  1. -trusted_roots=<root_pem_path>: the PCK certificate chain must verify up
     to the same trust anchor verify.py's verify_quote() uses, not check's
     embedded root. With the quote signature, QE report signature and QE
     report REPORTDATA checks that check always does, this covers
     verify_quote()'s steps 1-4.
  2. -report_data=<nonce>: verify_quote()'s step 5 (a FRESH quote).
  3. -get_collateral=true -check_crl=true: TCB status, QE identity and
     revocation, from live Intel PCS collateral (both default to false).
  4. -td_attributes, -mr_td, -rtmrs: the measured values equal the expected
     ones. check leaves a field unchecked if its flag is unset or empty, so
     check_quote() refuses to run unless all six expected values are given
     and have the right length.
Only exit code 0 counts as success.

measurements() reads td_attributes, mr_td and rtmr0-3 out of a quote (e.g. to
write the key server's expected values). It does not check the quote's
signature: the values can be trusted only for a quote that has been checked.

check_quote() and measurements() raise TdxCheckError on failure.
"""
import struct
import subprocess

TDX_REPORTDATA_LEN = 64
CHECK_TIMEOUT = 180  # seconds; longer than check's own -timeout (2 min) for Intel PCS retries

CHECK_EXIT_REASONS = {
    1: "check was misused",
    2: "quote verification failed",
    3: "could not get collateral from Intel PCS",
    4: "quote did not match the expected values",
}

# ---- Quote v4 ABI offsets (from go-tdx-guest/abi/abi.go) ------------------

HEADER_SIZE = 0x30
TD_QUOTE_BODY_SIZE = 0x248
QUOTE_BODY_START = HEADER_SIZE
QUOTE_BODY_END = QUOTE_BODY_START + TD_QUOTE_BODY_SIZE  # 0x278

HEADER_VERSION_START = 0x00
QUOTE_VERSION = 4

TD_ATTRIBUTES_START = 0x78
TD_ATTRIBUTES_LEN = 0x08
TD_MR_TD_START = 0x88
TD_MR_TD_LEN = 0x30
TD_RTMRS_START = 0x148
TD_RTMR_LEN = 0x30
TD_RTMR_COUNT = 4

EXPECTED_NAMES = ("td_attributes", "mr_td", "rtmr0", "rtmr1", "rtmr2", "rtmr3")


class TdxCheckError(Exception):
    pass


def _le16(buf: bytes, off: int) -> int:
    return int(struct.unpack_from("<H", buf, off)[0])


def _expected_len(name: str) -> int:
    if name == "td_attributes":
        return TD_ATTRIBUTES_LEN
    if name == "mr_td":
        return TD_MR_TD_LEN
    if name in (f"rtmr{i}" for i in range(TD_RTMR_COUNT)):
        return TD_RTMR_LEN
    raise TdxCheckError(f"no length known for expected value {name}")


def _check_args(root_pem_path: str, expected_reportdata: bytes, expected: dict[str, str]) -> list[str]:
    if len(expected_reportdata) != TDX_REPORTDATA_LEN:
        raise TdxCheckError(f"expected reportdata must be {TDX_REPORTDATA_LEN} bytes, got {len(expected_reportdata)}")

    values = {}
    for name in EXPECTED_NAMES:
        if name not in expected:
            raise TdxCheckError(f"no expected value for {name}")
        try:
            value = bytes.fromhex(expected[name])
        except ValueError:
            raise TdxCheckError(f"expected value for {name} is not hex")
        want = _expected_len(name)
        if len(value) != want:
            raise TdxCheckError(f"expected value for {name} must be {want} bytes, got {len(value)}")
        values[name] = value.hex()

    rtmrs = ",".join(values[f"rtmr{i}"] for i in range(TD_RTMR_COUNT))
    return [
        "-in=-",
        "-inform=bin",
        f"-trusted_roots={root_pem_path}",
        "-get_collateral=true",
        "-check_crl=true",
        f"-report_data={expected_reportdata.hex()}",
        f"-td_attributes={values['td_attributes']}",
        f"-mr_td={values['mr_td']}",
        f"-rtmrs={rtmrs}",
    ]


def measurements(quote: bytes) -> dict[str, str]:
    """Reads the measured values out of a TDX quote (v4). Does not check the
    quote's signature.

    Returns a dict keyed by EXPECTED_NAMES (td_attributes, mr_td, rtmr0-3) whose
    values are lowercase hex strings (16 digits for td_attributes, 96 for the
    others). Raises TdxCheckError on a malformed quote.
    """
    n = len(quote)
    if n < QUOTE_BODY_END:
        raise TdxCheckError(f"quote too small ({n} bytes)")
    version = _le16(quote, HEADER_VERSION_START)
    if version != QUOTE_VERSION:
        raise TdxCheckError(f"only QuoteV4 is supported (got version {version})")

    body = quote[QUOTE_BODY_START:QUOTE_BODY_END]
    values = {
        "td_attributes": body[TD_ATTRIBUTES_START:TD_ATTRIBUTES_START + TD_ATTRIBUTES_LEN],
        "mr_td": body[TD_MR_TD_START:TD_MR_TD_START + TD_MR_TD_LEN],
    }
    for i in range(TD_RTMR_COUNT):
        start = TD_RTMRS_START + i * TD_RTMR_LEN
        values[f"rtmr{i}"] = body[start:start + TD_RTMR_LEN]
    return {name: value.hex() for name, value in values.items()}


def check_quote(quote: bytes, root_pem_path: str, expected_reportdata: bytes, expected: dict[str, str],
                check_bin: str) -> None:
    """Checks a TDX quote (v4) by running `check` (at check_bin) once: verify_quote()'s
    steps plus TCB status, revocation and the expected values (keyed by
    EXPECTED_NAMES, hex). Raises TdxCheckError on any failure.
    """
    args = _check_args(root_pem_path, expected_reportdata, expected)
    try:
        proc = subprocess.run([check_bin, *args], input=quote, capture_output=True, timeout=CHECK_TIMEOUT)
    except OSError as e:
        raise TdxCheckError(f"cannot run check ({check_bin}): {e}")
    except subprocess.TimeoutExpired:
        raise TdxCheckError(f"check did not finish within {CHECK_TIMEOUT} seconds")

    if proc.returncode != 0:
        reason = CHECK_EXIT_REASONS.get(proc.returncode, "unexpected exit code")
        lines = proc.stderr.decode(errors="replace").strip().splitlines()
        detail = f": {lines[-1]}" if lines else ""
        raise TdxCheckError(f"check exited with {proc.returncode} ({reason}){detail}")
