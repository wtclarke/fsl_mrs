#!/usr/bin/env python

# fsl_mrs_preproc - wrapper script for single voxel MRS preprocessing
#
# Author: Saad Jbabdi <saad@fmrib.ox.ac.uk>
#         William Clarke <william.clarke@ndcn.ox.ac.uk>
#
# Copyright (C) 2019 University of Oxford
# SHBASECOPYRIGHT

# Quick imports
from fsl_mrs.auxiliary import configargparse
from fsl_mrs._version import __version__
from fsl_mrs.utils.splash import splash
import os.path as op
from os import mkdir
# NOTE!!!! THERE ARE MORE IMPORTS IN THE CODE BELOW (AFTER ARGPARSING)


def main():
    # Parse command-line arguments
    p = configargparse.ArgParser(
        add_config_file_help=False,
        description="FSL Magnetic Resonance Spectroscopy"
                    " - Complete non-edited SVS Preprocessing")

    p.add_argument('-v', '--version', action='version', version=__version__)

    required = p.add_argument_group('required arguments')
    optional = p.add_argument_group('additional options')

    # REQUIRED ARGUMENTS
    required.add_argument('--data',
                          required=True, type=str, metavar='<str>',
                          help='input files')
    required.add_argument('--reference',
                          required=True, type=str, metavar='<str>',
                          help='Reference non-water suppressed file')
    required.add_argument('--output',
                          required=True, type=str, metavar='<str>',
                          help='output folder')

    # ADDITIONAL OPTIONAL ARGUMENTS
    optional.add_argument('--quant', type=str,
                          default=None, metavar='<str>',
                          help='Water reference data for'
                               ' quantification (Optional).')
    optional.add_argument('--ecc', type=str,
                          default=None, metavar='<str>',
                          help='Water reference data for eddy'
                               ' current correction (Optional).')
    optional.add_argument('--noise', type=str,
                          default=None, metavar='<str>',
                          help='Noise data data for estimating coil covariance'
                               ' (used during coil combination, optional).')
    optional.add_argument('--target', type=str,
                          default=None, metavar='<str>',
                          help='Target data for cross-correlation alignment to basis set.')
    optional.add_argument('--align-xcorr', action="store_true",
                          help='Perform dynamic alignment using cross correlation, requires target. '
                               'Dangerous for low-to-medium SNR data. Check report outputs.')
    optional.add_argument('--fmrs', action="store_true",
                          help='Preprocessing for fMRS, automatically sets noremoval and noaverage arguments')
    optional.add_argument('--noremoval', action="store_false", dest='unlike',
                          help='Do not remove unlike averages.')
    optional.add_argument('--noaverage', action="store_false", dest='average',
                          help='Do not average repetitions.')
    optional.add_argument('--noalign', action="store_false", dest='align',
                          help='Do not align dynamics.')
    optional.add_argument(
        '--align_limits',
        type=float,
        nargs=2,
        metavar=('<lower-limit>', '<upper-limit>'),
        default=(0.2, 4.2),
        help='ppm limits of alignment window (default=0.2->4.2)')
    optional.add_argument(
        '--align_window',
        type=int,
        help='Alignment window size. Disabled by default, but useful for low SNR data.')
    optional.add_argument('--remove-water', action="store_true",
                          help='Apply HLSVD for residual water removal (replaces --hlsvd option).')
    optional.add_argument('--hlsvd', action="store_true",
                          help=configargparse.SUPPRESS)
    optional.add_argument('--truncate-fid', type=int, metavar='POINTS',
                          help='Remove points at the start of the fid (replaces --leftshift option).')
    optional.add_argument('--leftshift', type=int, metavar='POINTS',
                          help=configargparse.SUPPRESS)
    optional.add_argument('--t1', type=str, default=None, metavar='IMAGE',
                          help='structural image (for report)')
    optional.add_argument('--verbose', action="store_true",
                          help='spit out verbose info')
    optional.add_argument('--overwrite', action="store_true",
                          help='overwrite existing output folder')
    optional.add_argument('--report', action="store_true",
                          help='Generate report in output folder')
    optional.add('--config', required=False, is_config_file=True,
                 help='configuration file')

    # Parse command-line arguments
    args = p.parse_args()

    # Shorthand verbose printing
    def verbose_print(x):
        if args.verbose:
            print(x)

    # Output kickass splash screen
    if args.verbose:
        splash(logo='mrs')

    if args.fmrs:
        verbose_print('Running in fMRS mode:')
        verbose_print('  --noremoval and --noaverage set.')
        args.average = False
        args.unlike = False

    # ######################################################
    # DO THE IMPORTS AFTER PARSING TO SPEED UP HELP DISPLAY
    import shutil
    from fsl_mrs.utils.preproc import nifti_mrs_proc
    from fsl_mrs.utils import plotting
    from fsl_mrs.utils import mrs_io
    # ######################################################

    # Check if output folder exists
    overwrite = args.overwrite
    if op.exists(args.output):
        if not overwrite:
            print(f"Folder '{args.output}' exists."
                  "Are you sure you want to delete it? [Y,N]")
            response = input()
            overwrite = response.upper() == "Y"
        if not overwrite:
            print('Early stopping...')
            exit()
        else:
            shutil.rmtree(args.output)
            mkdir(args.output)
    else:
        mkdir(args.output)

    # Save chosen arguments
    with open(op.join(args.output, "options.txt"), "w") as f:
        # write software version
        f.write(f"FSL-MRS version {__version__}")
        f.write("\n--------\n")
        # write arguments
        f.write(str(args))
        f.write("\n--------\n")
        f.write(p.format_values())

    if args.report:
        report_dir = args.output
    else:
        # Will suppress report generation
        report_dir = None

    # ######  Do the work #######
    verbose_print('Load the data....')

    # Read the data
    # Suppressed data
    supp_data = mrs_io.read_FID(args.data)
    verbose_print(f'.... Found data with shape {supp_data.shape}.\n\n')
    if supp_data.dim_tags == [None, None, None]:
        print(
            'This data contains no unaveraged transients or uncombined coils. '
            'Please carefully ascertain what pre-processing has already taken place, '
            'before running appropriate individual steps using fsl_mrs_proc. '
            'Note, no pre-processing may be necessary.')
        return 1

    # Reference data
    ref_data = mrs_io.read_FID(args.reference)
    verbose_print(f'.... Found reference with shape {ref_data.shape}.\n\n')

    if args.quant:
        # Separate quant data
        quant_data = mrs_io.read_FID(args.quant)
        verbose_print(f'.... Found quant with shape {quant_data.shape}.\n\n')
    else:
        quant_data = None

    if args.ecc:
        # Separate ecc data
        ecc_data = mrs_io.read_FID(args.ecc)
        verbose_print(f'.... Found ecc with shape {ecc_data.shape}.\n\n')
    else:
        ecc_data = None

    # Target data
    if args.target:
        target_data = mrs_io.read_FID(args.target)
        verbose_print(f'.... Found target with shape {target_data.shape}.\n\n')

    # Determine if coils have been combined already
    verbose_print('.... Determine if coil combination is needed')
    if 'DIM_COIL' in supp_data.dim_tags:
        do_coil_combine = True
        verbose_print('  ----> YES.\n')
    else:
        do_coil_combine = False
        verbose_print('   ----> NO.\n')

    # Do preproc
    verbose_print('Begin pre-processing.... ')

    def has_multiple_dynamics(dat):
        return ('DIM_DYN' in dat.dim_tags) and (dat.shape[dat.dim_position('DIM_DYN')] > 1)

    if do_coil_combine:
        verbose_print('... Coil Combination ...')

        if has_multiple_dynamics(ref_data):
            avg_ref_data = nifti_mrs_proc.average(ref_data, 'DIM_DYN')
        else:
            avg_ref_data = ref_data

        no_prewhiten = False
        if args.noise:
            import numpy as np
            noise = mrs_io.read_FID(args.noise)
            noise = np.swapaxes(
                noise[:],
                noise.dim_position('DIM_COIL'),
                -1)
            noise = noise.reshape(-1, noise.shape[-1]).T
            covariance = None
        else:
            # No noise input, but estimate a single coil covariance from the suppressed data
            # (more likely to have more data).
            noise = None
            from fsl_mrs.utils.preproc.combine import estimate_noise_cov, CovarianceEstimationError
            import numpy as np
            stacked_data = []
            for dd, _ in supp_data.iterate_over_dims(
                    dim='DIM_COIL',
                    iterate_over_space=True,
                    reduce_dim_index=True):
                stacked_data.append(dd)
            try:
                covariance = estimate_noise_cov(np.asarray(stacked_data))
            except CovarianceEstimationError as exc:
                # If the attempt to form a covariance fails, disable prewhitening
                verbose_print(str(exc))
                verbose_print("Disabling prewhitening in coil combination.")
                no_prewhiten = True

        supp_data = nifti_mrs_proc.coilcombine(
            supp_data,
            reference=avg_ref_data,
            report=report_dir,
            noise=noise,
            covariance=covariance,
            no_prewhiten=no_prewhiten)
        ref_data = nifti_mrs_proc.coilcombine(
            ref_data,
            reference=avg_ref_data,
            noise=noise,
            covariance=covariance,
            no_prewhiten=no_prewhiten)

        if args.quant is not None:
            quant_data = nifti_mrs_proc.coilcombine(
                quant_data,
                reference=avg_ref_data,
                noise=noise,
                covariance=covariance,
                no_prewhiten=no_prewhiten)
        if args.ecc is not None:
            ecc_data = nifti_mrs_proc.coilcombine(
                ecc_data,
                reference=avg_ref_data,
                noise=noise,
                covariance=covariance,
                no_prewhiten=no_prewhiten)

    if args.align:
        verbose_print('... Align Dynamics (1st iteration) ...')
        if args.target and args.align_xcorr:
            supp_data = nifti_mrs_proc.align(
                supp_data,
                'DIM_DYN',
                method='xcorr',
                target=target_data,
                ppmlim=args.align_limits,
                report=report_dir)
        else:
            supp_data = nifti_mrs_proc.align(
                supp_data,
                'DIM_DYN',
                ppmlim=args.align_limits,
                window=args.align_window,
                report=report_dir)

        if has_multiple_dynamics(ref_data):
            ref_data = nifti_mrs_proc.align(ref_data, 'DIM_DYN', ppmlim=(0, 8))
        if args.quant is not None and has_multiple_dynamics(quant_data):
            quant_data = nifti_mrs_proc.align(quant_data, 'DIM_DYN', ppmlim=(0, 8))
        if args.ecc is not None and has_multiple_dynamics(ecc_data):
            ecc_data = nifti_mrs_proc.align(ecc_data, 'DIM_DYN', ppmlim=(0, 8))

    # Bad average removal on the suppressed data
    if args.unlike:
        verbose_print('... Removing unlike averages (>2.58\u03C3 from mean) ...')

        supp_data, bd_data = nifti_mrs_proc.remove_unlike(supp_data,
                                                          sdlimit=2.58,
                                                          niter=1,
                                                          ppmlim=(0, 4.2),
                                                          report=report_dir)
        if bd_data is None:
            bd_shape = 0
        elif bd_data.ndim == 4:
            bd_shape = 1
        else:
            bd_shape = bd_data.shape[4]
        if supp_data is None:
            supp_shape = 0
        elif supp_data.ndim == 4:
            supp_shape = 1
        else:
            supp_shape = supp_data.shape[4]
        verbose_print(f'{bd_shape}/{supp_shape + bd_shape} '
                      'bad averages identified and removed.')

        # After removal repeat frequency and phase align the FIDs
        if args.align:
            verbose_print('... Align Dynamics (2nd iteration) ...')
            if args.target and args.align_xcorr:
                supp_data = nifti_mrs_proc.align(
                    supp_data,
                    'DIM_DYN',
                    method='xcorr',
                    target=target_data,
                    ppmlim=args.align_limits,
                    report=report_dir)
            else:
                supp_data = nifti_mrs_proc.align(
                    supp_data,
                    'DIM_DYN',
                    ppmlim=args.align_limits,
                    window=args.align_window,
                    report=report_dir)

    # Average the data (if asked to do so)
    if args.average:
        verbose_print('... Average FIDs ...')
        supp_data = nifti_mrs_proc.average(supp_data, 'DIM_DYN', report=report_dir)
        if has_multiple_dynamics(ref_data):
            ref_data = nifti_mrs_proc.average(ref_data, 'DIM_DYN')
        if args.quant is not None and has_multiple_dynamics(quant_data):
            quant_data = nifti_mrs_proc.average(quant_data, 'DIM_DYN')

    # Always average ecc if it exists as a separate scan
    if args.ecc is not None and has_multiple_dynamics(ecc_data):
        ecc_data = nifti_mrs_proc.average(ecc_data, 'DIM_DYN')

    # Eddy current correction
    verbose_print('... ECC correction ...')
    if args.ecc is not None:
        eccRef = ecc_data
    else:
        if has_multiple_dynamics(ref_data):
            eccRef = nifti_mrs_proc.average(ref_data, 'DIM_DYN')
        else:
            eccRef = ref_data

    supp_data = nifti_mrs_proc.ecc(supp_data, eccRef, report=report_dir)
    ref_data = nifti_mrs_proc.ecc(ref_data, eccRef)
    # Typically if a separate "quantification" water reference
    #  has been collected it will have most gradients removed
    # (OVS and water suppression), therefore use it as it's own reference.
    if args.quant is not None:
        quant_data = nifti_mrs_proc.ecc(quant_data, quant_data)

    # if neither is set, then read the points before echo from the header
    if not (args.leftshift or args.truncate_fid) and 'AcquisitionStartTime' in supp_data.hdr_ext:
        args.truncate_fid = round(supp_data.hdr_ext['AcquisitionStartTime'] / supp_data.dwelltime)

    if args.leftshift or args.truncate_fid:
        verbose_print('... Truncation ...')
        trunc_amount = args.truncate_fid if args.truncate_fid else args.leftshift
        supp_data = nifti_mrs_proc.truncate_or_pad(supp_data, -trunc_amount, 'first', report=report_dir)
        ref_data = nifti_mrs_proc.truncate_or_pad(ref_data, -trunc_amount, 'first')
        if args.quant is not None:
            quant_data = nifti_mrs_proc.truncate_or_pad(quant_data, -trunc_amount, 'first')
        if args.target:
            # Truncate at last point as we presume the input from basis2spec has no first order phase already
            target_data = nifti_mrs_proc.truncate_or_pad(target_data, -trunc_amount, 'last')

    # HLSVD
    if args.remove_water or args.hlsvd:
        if not args.average:
            print('Warning: Running HLSVD water removal on each unaveraged dynamic might take a long time, '
                  'and potentially introduce high variance.')
        verbose_print('... Residual water removal ...')
        hlsvdlimits = [-0.25, 0.25]
        supp_data = nifti_mrs_proc.remove_peaks(supp_data, hlsvdlimits, limit_units='ppm', report=report_dir)

    # Align / phase to basis et or target value
    if args.target:
        # Align using target
        supp_data = nifti_mrs_proc.align(
            supp_data,
            method='xcorr',
            target=target_data,
            report=report_dir,
            ppmlim=args.align_limits)
    else:
        # Apply shift to reference
        verbose_print('... Shifting tCr to 3.027 ...')
        supp_data = nifti_mrs_proc.shift_to_reference(
            supp_data,
            3.027,
            (2.9, 3.1),
            use_avg=not args.average,
            report=report_dir)

        # Apply phasing based on a single peak (tCr)
        verbose_print('... Phasing on tCr ...')
        supp_data = nifti_mrs_proc.phase_correct(
            supp_data,
            (2.9, 3.1),
            use_avg=not args.average,
            report=report_dir)

    if args.quant is not None:
        final_wref = nifti_mrs_proc.phase_correct(quant_data, (4.55, 4.7), hlsvd=False, report=report_dir)
    else:
        final_wref = nifti_mrs_proc.phase_correct(ref_data, (4.55, 4.7), hlsvd=False, report=report_dir)

    # Save the data
    verbose_print('... Saving data ...')
    supp_data.save(op.join(args.output, 'metab'))
    final_wref.save(op.join(args.output, 'wref'))

    # Produce full html report
    if args.report:
        import subprocess
        import glob
        verbose_print('Create report')
        htmlfiles = glob.glob(op.join(args.output, '*.html'))
        subprocess.call(['merge_mrs_reports', '-d',
                         op.join(args.output, 'metab'),
                         '-o', args.output,
                         '--delete'] + htmlfiles)

        if args.t1 is not None:
            fig = plotting.plot_world_orient(args.t1, args.data)
            fig.savefig(op.join(args.output, 'voxel_location.png'))


if __name__ == '__main__':
    main()
