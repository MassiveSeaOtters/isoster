import json
import signal
from pathlib import Path

import numpy as np
import pytest
import yaml
from astropy.io import fits

from benchmarks.exhausted.adapters.base import GalaxyBundle, GalaxyMetadata
from benchmarks.exhausted.adapters.huang2013_scenarios import (
    Huang2013ScenariosAdapter,
)
from benchmarks.exhausted.fitters.photutils_fitter import run_one_arm
from benchmarks.exhausted.orchestrator.config_loader import load_campaign


def test_noiseless_scenario_is_discovered_and_loaded(tmp_path: Path) -> None:
    galaxy_dir = tmp_path / "TEST001"
    galaxy_dir.mkdir()
    fits.PrimaryHDU(data=[[1.0, 2.0], [3.0, 4.0]]).writeto(galaxy_dir / "TEST001_noiseless_z005.fits")

    adapter = Huang2013ScenariosAdapter(tmp_path, depths=["noiseless"], redshift_tags=["005"])

    assert adapter.list_galaxies() == ["TEST001/noiseless_z005"]
    bundle = adapter.load_galaxy("TEST001/noiseless_z005")
    assert bundle.metadata.extra["depth"] == "noiseless"


def test_campaign_can_select_existing_arms(tmp_path: Path) -> None:
    campaign_path = tmp_path / "campaign.yaml"
    campaign_path.write_text(
        yaml.safe_dump(
            {
                "campaign_name": "selected",
                "output_root": str(tmp_path / "output"),
                "tools": {
                    "isoster": {
                        "enabled": True,
                        "arms_file": "benchmarks/exhausted/configs/isoster_arms.yaml",
                        "select_arms": ["reg_outer_damp", "ref_default"],
                    }
                },
                "isoster_harmonic_sweeps": [],
                "datasets": {},
            }
        )
    )

    plan = load_campaign(campaign_path)

    assert list(plan.tools["isoster"].arms) == ["reg_outer_damp", "ref_default"]
    assert "select_arms" not in plan.tools["isoster"].extra


def test_campaign_rejects_unknown_selected_arm(tmp_path: Path) -> None:
    campaign_path = tmp_path / "campaign.yaml"
    campaign_path.write_text(
        yaml.safe_dump(
            {
                "campaign_name": "bad",
                "output_root": str(tmp_path / "output"),
                "tools": {
                    "isoster": {
                        "enabled": True,
                        "arms_file": "benchmarks/exhausted/configs/isoster_arms.yaml",
                        "select_arms": ["missing"],
                    }
                },
                "datasets": {},
            }
        )
    )

    with pytest.raises(ValueError, match="unknown arm"):
        load_campaign(campaign_path)


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="SIGALRM is unavailable")
def test_photutils_timeout_is_retained_as_a_failed_record(monkeypatch, tmp_path: Path) -> None:
    from photutils.isophote import Ellipse

    def hang_forever(*_args, **_kwargs):
        while True:
            pass

    monkeypatch.setattr(Ellipse, "fit_image", hang_forever)
    bundle = GalaxyBundle(
        metadata=GalaxyMetadata(
            galaxy_id="timeout_case",
            dataset="test",
            pixel_scale_arcsec=0.168,
            sb_zeropoint=27.0,
            effective_Re_pix=4.0,
        ),
        image=np.ones((21, 21)),
        variance=None,
        mask=None,
        initial_geometry={"x0": 10.0, "y0": 10.0, "eps": 0.2, "pa": 0.0, "sma0": 3.0},
    )

    row = run_one_arm(
        bundle,
        "timeout",
        {},
        tmp_path,
        write_qa=False,
        write_model_fits=False,
        timeout=0.05,
    )

    assert row["status"] == "failed"
    assert row["error_msg"] == "timeout after 0.05s"
    record = json.loads((tmp_path / "run_record.json").read_text())
    assert record["status"] == "failed"
    assert record["error_msg"] == "timeout after 0.05s"
