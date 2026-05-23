import basicsr
print('basicsr version:', basicsr.__version__)
try:
    from basicsr.models.archs.NAFNet_arch import NAFNet
    print('NAFNet import OK')
except Exception as e:
    print('NAFNet IMPORT FAILED:', type(e).__name__, str(e))
try:
    from basicsr.models.archs.local_arch import Local_Base
    print('Local_Base import OK')
except Exception as e:
    print('Local_Base IMPORT FAILED:', type(e).__name__, str(e))
