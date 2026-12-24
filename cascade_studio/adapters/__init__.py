"""배치 요청 형식(codec)과 전송(transport). 목과 실제 API가 같은 JSONL 경로를 지난다."""

from cascade_studio.adapters.base import Codec, LabelRequest, LabelResponse, Transport
from cascade_studio.adapters.codecs import codec_for
from cascade_studio.adapters.mock import MockTransport

__all__ = ["Codec", "LabelRequest", "LabelResponse", "MockTransport", "Transport", "codec_for"]
