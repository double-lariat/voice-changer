import sys

def patch_file(fname):
    with open(fname, 'r') as f:
        content = f.read()

    new_content = content.replace(
        "x = x + x_source",
        "try:\n                    x = x + x_source\n                except Exception as e:\n                    print(f'x shape: {x.shape}, x_source shape: {x_source.shape}')\n                    raise e"
    )
    new_content = new_content.replace(
        "x = self.emb_phone(phone) + self.emb_pitch(pitch)",
        "try:\n            x = self.emb_phone(phone) + self.emb_pitch(pitch)\n        except Exception as e:\n            print(f'phone shape: {phone.shape}, pitch shape: {pitch.shape}')\n            raise e"
    )
    with open(fname, 'w') as f:
        f.write(new_content)

patch_file("rvc_arch.py")

def patch_rad():
    with open('rvc_arch.py', 'r') as f:
        content = f.read()
    new_content = content.replace(
        "rad += F.pad(rad_acc, (0, 0, 1, 0), mode='constant')",
        "try:\n            rad += F.pad(rad_acc, (0, 0, 1, 0), mode='constant')\n        except Exception as e:\n            print(f'rad shape: {rad.shape}, rad_acc padded: {F.pad(rad_acc, (0,0,1,0)).shape}')\n            raise e"
    )
    with open('rvc_arch.py', 'w') as f:
        f.write(new_content)

patch_rad()

def patch_rad_init():
    with open('rvc_arch.py', 'r') as f:
        content = f.read()
    new_content = content.replace(
        "rad = f0 / self.sampling_rate * a",
        "try:\n            rad = f0 / self.sampling_rate * a\n        except Exception as e:\n            print(f'f0 shape: {f0.shape}, a shape: {a.shape}')\n            raise e"
    )
    with open('rvc_arch.py', 'w') as f:
        f.write(new_content)

patch_rad_init()
