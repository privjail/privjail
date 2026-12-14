"""privjail_fs.attestation -- TDX remote attestation building blocks.

- check: verifier-side -- check a TDX quote (v4) with go-tdx-guest's `check`
  tool against a nonce and the expected measured values; read the measured
  values out of a quote.
- net: exact-length socket I/O and a length-prefixed framing shared by the
  gateway and the key server.
- quote: attester-side -- fetch a TDX ECDSA quote via configfs-tsm.
- verify: verifier-side -- verify a TDX ECDSA quote (v4). No longer used by
  the key server (see check); kept for reference.
"""
