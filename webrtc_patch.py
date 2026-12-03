"""Fix for the live webcam hanging at "connecting" (aiortc + OpenSSL >= 3.5).

Symptom: the browser shows the camera preview, but after START the stream never
begins. The WebRTC connection stays in "connecting" and aiortc logs
"DTLS handling timeout".

Cause: the OpenSSL bundled with recent `cryptography` wheels (3.5+) speaks DTLS 1.3 and
adds a post-quantum hybrid key share (X25519MLKEM768, ~1.2 KB) to the ClientHello.
The ClientHello then becomes a single ~1650-byte record. aiortc reads OpenSSL's output
in 1500-byte chunks, which splits that record in two, and the second chunk does not
start with a DTLS content-type byte, so the peer discards it. The handshake can never
complete. (Capping the DTLS MTU does not help: OpenSSL does not fragment this record.)

Fix: offer only the classic ECDHE groups (X25519, P-256), as WebRTC endpoints
did before. The ClientHello shrinks to ~290 bytes, and Chrome, Safari and Firefox
all support these groups. As a safeguard, the BIO is also drained completely on
every flush, so no queued datagram is left behind.

Also: aiortc's video encoders default to a low bitrate (VP8: 500 kbps, capped at 1.5 Mbps),
which makes the returned (annotated) stream look blocky. We raise the defaults and caps.

Import this module once before any WebRTC connection is created (app.py does).
"""
from OpenSSL import SSL
from OpenSSL._util import lib as _lib
from aiortc import rtcdtlstransport as _dtls
from aiortc.codecs import h264 as _h264, vpx as _vpx

DTLS_GROUPS = b"X25519:P-256"

_orig_create_ctx = _dtls.RTCCertificate._create_ssl_context


def _create_ssl_context_classic_groups(self, srtp_profiles):
    ctx = _orig_create_ctx(self, srtp_profiles)
    _lib.SSL_CTX_set1_curves_list(ctx._context, DTLS_GROUPS)
    return ctx


async def _write_ssl_all(self) -> None:
    """Flush every pending datagram, not just the first one."""
    while True:
        try:
            data = self._ssl.bio_read(1500)
        except SSL.Error:
            data = b""
        if not data:
            return
        await self.transport._send(data)
        self._RTCDtlsTransport__tx_bytes += len(data)
        self._RTCDtlsTransport__tx_packets += 1


if not getattr(_dtls.RTCDtlsTransport, "_ar_patched", False):
    _dtls.RTCCertificate._create_ssl_context = _create_ssl_context_classic_groups
    _dtls.RTCDtlsTransport._write_ssl = _write_ssl_all
    _dtls.RTCDtlsTransport._ar_patched = True

# ---- video quality: higher encoder bitrate for the annotated stream sent back to the browser
_vpx.DEFAULT_BITRATE, _vpx.MIN_BITRATE, _vpx.MAX_BITRATE = 3_000_000, 1_000_000, 8_000_000
_h264.DEFAULT_BITRATE, _h264.MIN_BITRATE, _h264.MAX_BITRATE = 3_000_000, 1_000_000, 8_000_000
