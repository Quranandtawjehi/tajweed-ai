"""Export the Quran phonetic model to ONNX (int8) for the phone app."""
import sys, torch
from transformers import Wav2Vec2ForCTC
from onnxruntime.quantization import quantize_dynamic, QuantType

out = sys.argv[1] if len(sys.argv) > 1 else "model.onnx"
m = Wav2Vec2ForCTC.from_pretrained("TBOGamer22/wav2vec2-quran-phonetics").eval()
torch.onnx.export(m, (torch.randn(1, 48000),), "w2v_fp32.onnx", input_names=["input_values"],
                  output_names=["logits"], dynamic_axes={"input_values": {1: "t"}, "logits": {1: "f"}},
                  opset_version=17, dynamo=False)
quantize_dynamic("w2v_fp32.onnx", out, weight_type=QuantType.QUInt8)
print("saved", out)
