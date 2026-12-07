"""basis2spec - Create a NIfTI-MRS spectrum from a basis set

Author: William Clarke <william.clarke@ndcn.ox.ac.uk>

Copyright (C) 2026 University of Oxford"""

# Quick imports
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fsl_mrs import NIFTI_MRS
    from fsl_mrs.core.basis import Basis

import argparse
from pathlib import Path


def basis2spec(
        basis: Path | str | Basis,
        ref: NIFTI_MRS,
        linewidth: float = 0,
        ignore: None | list[str] = None,
        concentrations: None | dict[str, float] | list[float] = None) -> NIFTI_MRS:
    """Construct an ideal, noiseless spectrum from a basis set

    :param basis: Path to basis or Basis object
    :type basis: Path | str | Basis
    :param ref: Reference sepctrum, the ideal will match the bandwidth and resolution.
    :type ref: NIFTI_MRS
    :param linewidth: Additional lorentzian linebroadening applied ot basis spectra, defaults to 0
    :type linewidth: float, optional
    :param ignore: List of metabolites to ignore, defaults to None
    :type ignore: None | list[str], optional
    :param concentrations: Optional dict to control concentrations, defaults to None
    :type concentrations: None | dict[str, float] | list[float], optional
    :return: Ideal spectrum
    :rtype: NIFTI_MRS
    """

    from math import pi

    from fsl_mrs.utils.synthetic import syntheticFromBasisFile

    return syntheticFromBasisFile(
            basisFile=basis,
            ignore=ignore,
            broadening=(linewidth * pi, 0),
            noisecovariance=[[0.0]],
            points=ref.shape[3],
            bandwidth=ref.bandwidth,
            nifti_output=True,
            concentrations=concentrations
        )[0]


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="FSL-MRS: create a NIfTI-MRS formatted spectrum from a basis set",
        add_help=True)

    parser.add_argument(
        '--basis',
        required=True,
        type=Path,
        metavar='<BASIS DIR>',
        help='FSL-MRS formatted basis folder containing basis spectra')
    parser.add_argument(
        '--reference',
        required=True,
        type=Path,
        help='Reference spectrum. Number of spectral points and dwell time set from reference. NIfTI-MRS format.')
    parser.add_argument(
        '--output',
        required=True,
        type=Path,
        metavar='<PATH>',
        help='Output file path, parent folders created if required.')
    parser.add_argument(
        '--linewidth',
        required=False,
        type=float,
        default=0,
        help='Lorentzian broadening applied to basis spectrum. Default is no broadening.')
    parser.add_argument(
        '--ignore',
        required=False,
        nargs='+',
        type=str,
        help='Lorentzian broadening applied to basis spectrum.')

    args = parser.parse_args()

    from fsl_mrs.utils import mrs_io

    ref = mrs_io.read_FID(args.reference)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    basis2spec(
        args.basis,
        ref,
        linewidth=args.linewidth,
        ignore=args.ignore
    ).save(args.output)


if __name__ == '__main__':
    main()
