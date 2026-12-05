"""Values hidden under a mask leak into the default cubic read.

The "bright star" variant also has wings outside the mask, so it is not a clean leak test;
the "only inside the mask" variants are. A Sersic galaxy (noise 1, seed 9) with a region at (130, 115), radius 9 px, that is
masked in every case; only the pixel values under the mask change. Reference: the
plain galaxy with the same mask. For each variant, the fitted profile (default cubic,
then bilinear) is compared with the reference: the largest |intens - ref| in units of
the reference intens_err over rings with sma 20-45 (the rings that pass the masked
region), and the ring count.
"""
import warnings
import numpy as np
from common_new import banner, sersic
from isoster import fit_image
from isoster.config import IsosterConfig

banner()
SHAPE = (201, 201)
IMG, _ = sersic(SHAPE, noise=1.0, seed=9)
yy, xx = np.mgrid[:201, :201]
r_star = np.hypot(xx - 130, yy - 115)
MASK = r_star < 9
warnings.simplefilter("ignore")
star = 2e4 * (1 + (r_star / 2.0) ** 2) ** -2.5  # Moffat-like star, peak 2e4
variants = {
    "bright star under the mask (peak 2e4)": IMG + star,
    "star light only inside the mask (peak 2e4)": IMG + np.where(MASK, star, 0.0),
    "star light only inside the mask (peak 2e3)": IMG + np.where(MASK, 0.1 * star, 0.0),
    "sentinel -999 under the mask": np.where(MASK, -999.0, IMG),
    "saturation 65535 under the mask": np.where(MASK, 65535.0, IMG),
    "masked array from np.ma.masked_greater(img+star, 50)": None,
    "zero under the mask": np.where(MASK, 0.0, IMG),
}
for interp in ("cubic", "bilinear"):
    cfg = IsosterConfig(sma0=10.0, maxsma=80.0, eps=0.3, pa=0.5, sampling_interpolation=interp)
    ref = fit_image(IMG, mask=MASK, config=cfg)["isophotes"]
    print(f"--- {interp}: reference {len(ref)} rings")
    for label, image in variants.items():
        if image is None:
            ma = np.ma.masked_greater(IMG + star, 50.0)
            ma.mask = ma.mask & (r_star < 20)  # only the star, not the galaxy core
            ma.mask |= MASK
            image_in, mask_in = ma, None
            # its reference: the plain galaxy with the masked array's own mask
            ref_here = fit_image(IMG, mask=np.ma.getmaskarray(ma), config=cfg)["isophotes"]
        else:
            image_in, mask_in, ref_here = image, MASK, ref
        res = fit_image(image_in, mask=mask_in, config=cfg)["isophotes"]
        if len(res) != len(ref_here):
            print(f"   {label:55s} rings {len(res)} vs {len(ref_here)}")
            continue
        worst = max(abs(a["intens"] - b["intens"]) / b["intens_err"] for a, b in zip(res, ref_here) if 20 <= b["sma"] <= 45)
        k = max(((abs(a["intens"] - b["intens"]) / b["intens_err"], b["sma"], a["intens"] / b["intens"] - 1) for a, b in zip(res, ref_here) if 20 <= b["sma"] <= 45))
        print(f"   {label:55s} worst |delta intens| = {worst:.2f} x intens_err (sma {k[1]:.1f}, relative {k[2]:+.4f})")
