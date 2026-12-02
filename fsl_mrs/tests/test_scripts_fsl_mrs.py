'''FSL-MRS test script

Test the main svs fitting script

Copyright Will Clarke, University of Oxford, 2021'''

# Imports
import subprocess
import os.path as op
import json
import pandas as pd
from pathlib import Path
import sys
from typing import Any

# Files
testsPath = op.dirname(__file__)
data = {'metab': op.join(testsPath, 'testdata/fsl_mrs/metab.nii.gz'),
        'water': op.join(testsPath, 'testdata/fsl_mrs/wref.nii.gz'),
        'basis': op.join(testsPath, 'testdata/fsl_mrs/steam_basis'),
        'basis_default': op.join(testsPath, 'testdata/fsl_mrs/steam_basis_default_mm'),
        'seg': op.join(testsPath, 'testdata/fsl_mrs/segmentation.json')}


def test_fsl_mrs(tmp_path):

    subprocess.check_call(['fsl_mrs',
                           '--data', data['metab'],
                           '--basis', data['basis'],
                           '--output', tmp_path,
                           '--h2o', data['water'],
                           '--TE', '11',
                           '--metab_groups', 'Mac',
                           '--tissue_frac', data['seg'],
                           '--overwrite',
                           '--combine', 'Cr', 'PCr',
                           '--report'])

    assert (tmp_path / 'report.html').is_file()
    assert (tmp_path / 'summary.csv').is_file()
    assert (tmp_path / 'concentrations.csv').is_file()
    assert (tmp_path / 'qc.csv').is_file()
    assert (tmp_path / 'all_parameters.csv').is_file()
    assert (tmp_path / 'options.txt').is_file()
    assert (tmp_path / 'data.nii.gz').is_file()
    assert (tmp_path / 'basis').is_dir()
    assert (tmp_path / 'h2o.nii.gz').is_file()
    assert (tmp_path / 'quantification_info.csv').is_file()
    assert (tmp_path / 'correlation_matrix.csv').is_file()
    assert (tmp_path / 'correlation_matrix_metabs.csv').is_file()

    # read concentrations.csv and check that 'old_WRONG_molality' column does not exist
    concs = pd.read_csv(tmp_path / 'concentrations.csv')
    assert 'molality' in concs.iloc[0].values
    assert 'old_WRONG_molality' not in concs.iloc[0].values


def test_fsl_mrs_old_molality(tmp_path):

    subprocess.check_call(['fsl_mrs',
                           '--data', data['metab'],
                           '--basis', data['basis'],
                           '--output', tmp_path,
                           '--h2o', data['water'],
                           '--TE', '11',
                           '--metab_groups', 'Mac',
                           '--tissue_frac', data['seg'],
                           '--overwrite',
                           '--combine', 'Cr', 'PCr',
                           '--export_old_wrong_molality',
                           '--report'])

    assert (tmp_path / 'report.html').is_file()
    assert (tmp_path / 'summary.csv').is_file()
    assert (tmp_path / 'concentrations.csv').is_file()
    assert (tmp_path / 'qc.csv').is_file()
    assert (tmp_path / 'all_parameters.csv').is_file()
    assert (tmp_path / 'options.txt').is_file()
    assert (tmp_path / 'data.nii.gz').is_file()
    assert (tmp_path / 'basis').is_dir()
    assert (tmp_path / 'h2o.nii.gz').is_file()
    assert (tmp_path / 'quantification_info.csv').is_file()

    # read concentrations.csv and check if 'old_WRONG_molality' column exists
    concs = pd.read_csv(tmp_path / 'concentrations.csv')
    assert 'molality' in concs.iloc[0].values
    assert 'old_WRONG_molality' in concs.iloc[0].values


def test_fsl_mrs_models(tmp_path):
    cmd = ['fsl_mrs',
           '--data', data['metab'],
           '--basis', data['basis'],
           '--output', tmp_path,
           '--h2o', data['water'],
           '--TE', '11',
           '--metab_groups', 'Mac',
           '--tissue_frac', '0.45', '0.45', '0.1',
           '--overwrite',
           '--combine', 'Cr', 'PCr']

    subprocess.run(cmd)
    assert (tmp_path / 'summary.csv').is_file()
    assert (tmp_path / 'concentrations.csv').is_file()
    assert (tmp_path / 'qc.csv').is_file()
    assert (tmp_path / 'all_parameters.csv').is_file()
    assert (tmp_path / 'options.txt').is_file()
    assert (tmp_path / 'data.nii.gz').is_file()
    assert (tmp_path / 'basis').is_dir()
    assert (tmp_path / 'h2o.nii.gz').is_file()
    assert (tmp_path / 'quantification_info.csv').is_file()

    Path.unlink((tmp_path / 'concentrations.csv'))
    subprocess.run(cmd + ['--lorentzian',])
    assert (tmp_path / 'concentrations.csv').is_file()

    Path.unlink((tmp_path / 'concentrations.csv'))
    subprocess.run(cmd + ['--lorentzian', '--free_shift'])
    assert (tmp_path / 'concentrations.csv').is_file()

    Path.unlink((tmp_path / 'concentrations.csv'))
    subprocess.run(cmd + ['--free_shift',])
    assert (tmp_path / 'concentrations.csv').is_file()


def test_no_fractions(tmp_path):

    subprocess.check_call(['fsl_mrs',
                           '--data', data['metab'],
                           '--basis', data['basis'],
                           '--output', tmp_path,
                           '--h2o', data['water'],
                           '--TE', '11',
                           '--metab_groups', 'Mac',
                           '--overwrite',
                           '--combine', 'Cr', 'PCr',
                           '--report'])

    assert (tmp_path / 'report.html').is_file()
    assert (tmp_path / 'summary.csv').is_file()
    assert (tmp_path / 'concentrations.csv').is_file()
    assert (tmp_path / 'qc.csv').is_file()
    assert (tmp_path / 'all_parameters.csv').is_file()
    assert (tmp_path / 'options.txt').is_file()
    assert (tmp_path / 'data.nii.gz').is_file()
    assert (tmp_path / 'basis').is_dir()
    assert (tmp_path / 'h2o.nii.gz').is_file()

    # Check quantification section included
    from bs4 import BeautifulSoup
    with open(op.join(tmp_path, 'report.html')) as fp:
        soup = BeautifulSoup(fp, features="html.parser")
    assert soup.find_all("a", attrs={'name': "quantification"}) is not None


def test_no_ref(tmp_path):
    subprocess.check_call(['fsl_mrs',
                           '--data', data['metab'],
                           '--basis', data['basis'],
                           '--output', tmp_path,
                           '--metab_groups', 'Mac',
                           '--overwrite',
                           '--combine', 'Cr', 'PCr',
                           '--report'])

    assert (tmp_path / 'report.html').is_file()


def test_report_when_default_reference_metabolites_fit_zero(tmp_path: Path, monkeypatch: Any) -> None:
    from bs4 import BeautifulSoup
    from fsl_mrs.scripts import fsl_mrs as fsl_mrs_script
    from fsl_mrs.utils import fitting

    original_fit = fitting.fit_FSLModel

    def zero_default_reference_fit(mrs: Any, **kwargs: Any) -> Any:
        res = original_fit(mrs, **kwargs)
        for metab in ('Cr', 'PCr', 'Cr+PCr'):
            if metab in res.fitResults:
                res.fitResults[metab] = 0.0
        return res

    monkeypatch.setattr(fitting, 'fit_FSLModel', zero_default_reference_fit)
    monkeypatch.setattr(
        sys,
        'argv',
        ['fsl_mrs',
         '--data', data['metab'],
         '--basis', data['basis'],
         '--output', str(tmp_path),
         '--h2o', data['water'],
         '--TE', '11',
         '--metab_groups', 'Mac',
         '--tissue_frac', '0.45', '0.45', '0.1',
         '--overwrite',
         '--combine', 'Cr', 'PCr',
         '--report'])

    fsl_mrs_script.main()

    assert (tmp_path / 'report.html').is_file()
    assert (tmp_path / 'summary.csv').is_file()
    assert (tmp_path / 'concentrations.csv').is_file()
    assert (tmp_path / 'qc.csv').is_file()
    assert (tmp_path / 'all_parameters.csv').is_file()
    assert (tmp_path / 'quantification_info.csv').is_file()

    summary = pd.read_csv(tmp_path / 'summary.csv')
    assert 'Raw conc' in summary.columns
    assert '/Cr+PCr' not in summary.columns
    assert 'mM' not in summary.columns
    assert 'mMol/kg' not in summary.columns

    with open(tmp_path / 'report.html') as fp:
        soup = BeautifulSoup(fp, features="html.parser")
    assert soup.find("a", attrs={'name': "summary"}) is not None
    assert soup.find("a", attrs={'name': "quantification"}) is None
    assert soup.find("a", attrs={'name': "refs"}) is None


def test_alt_ref(tmp_path):

    subprocess.check_call(['fsl_mrs',
                           '--data', data['metab'],
                           '--basis', data['basis'],
                           '--output', tmp_path,
                           '--h2o', data['water'],
                           '--TE', '11',
                           '--metab_groups', 'Mac',
                           '--tissue_frac', '0.45', '0.45', '0.1',
                           '--overwrite',
                           '--combine', 'Cr', 'PCr',
                           '--combine', 'NAA', 'NAAG',
                           '--internal_ref', 'NAA', 'NAAG',
                           '--wref_metabolite', 'PCh',
                           '--ref_protons', '3',
                           '--ref_int_limits', '3.0', '3.4',
                           '--report'])

    assert op.exists(op.join(tmp_path, 'report.html'))
    assert op.exists(op.join(tmp_path, 'summary.csv'))
    assert op.exists(op.join(tmp_path, 'concentrations.csv'))
    assert op.exists(op.join(tmp_path, 'qc.csv'))
    assert op.exists(op.join(tmp_path, 'all_parameters.csv'))
    assert op.exists(op.join(tmp_path, 'options.txt'))


def test_alt_multiple_ref(tmp_path):

    subprocess.check_call(['fsl_mrs',
                           '--data', data['metab'],
                           '--basis', data['basis'],
                           '--output', tmp_path,
                           '--h2o', data['water'],
                           '--TE', '11',
                           '--metab_groups', 'Mac',
                           '--tissue_frac', '0.45', '0.45', '0.1',
                           '--overwrite',
                           '--combine', 'Cr', 'PCr',
                           '--combine', 'NAA', 'NAAG',
                           '--internal_ref', 'NAA', 'NAAG',
                           '--wref_metabolite', 'PCh', 'GPC',
                           '--ref_protons', '3',
                           '--ref_int_limits', '3.0', '3.4',
                           '--report'])

    assert (tmp_path / 'report.html').is_file()
    assert (tmp_path / 'summary.csv').is_file()
    assert (tmp_path / 'concentrations.csv').is_file()
    assert (tmp_path / 'qc.csv').is_file()
    assert (tmp_path / 'all_parameters.csv').is_file()
    assert (tmp_path / 'options.txt').is_file()


def test_fsl_mrs_default_mm(tmp_path, capfd):

    subprocess.check_call(['fsl_mrs',
                           '--data', data['metab'],
                           '--basis', data['basis_default'],
                           '--output', tmp_path,
                           '--h2o', data['water'],
                           '--TE', '11',
                           '--tissue_frac', '0.45', '0.45', '0.1',
                           '--report',
                           '--overwrite',
                           '--combine', 'Cr', 'PCr'])
    out, _ = capfd.readouterr()
    assert out == (
        'Default macromolecules (MM09, MM12, MM14, MM17, MM21) are present in the '
        'basis set. '
        'However they are not all listed in the --metab_groups. '
        'It is recommended that all default MM are assigned their own group. '
        'E.g. Use --metab_groups MM09 MM12 MM14 MM17 MM21\n')

    subprocess.check_call(['fsl_mrs',
                           '--data', data['metab'],
                           '--basis', data['basis_default'],
                           '--output', tmp_path,
                           '--h2o', data['water'],
                           '--TE', '11',
                           '--metab_groups', 'MM09', 'MM12', 'MM14', 'MM17', 'MM21',
                           '--tissue_frac', '0.45', '0.45', '0.1',
                           '--report',
                           '--overwrite',
                           '--combine', 'Cr', 'PCr'])

    assert (tmp_path / 'report.html').is_file()
    assert (tmp_path / 'summary.csv').is_file()
    assert (tmp_path / 'concentrations.csv').is_file()
    assert (tmp_path / 'qc.csv').is_file()
    assert (tmp_path / 'all_parameters.csv').is_file()
    assert (tmp_path / 'options.txt').is_file()
    assert (tmp_path / 'data.nii.gz').is_file()
    assert (tmp_path / 'basis').is_dir()
    assert (tmp_path / 'h2o.nii.gz').is_file()


def test_fsl_mrs_manual_t1_t2(tmp_path):
    t1_dict = {
        'H2O_GM': 1.0,
        'H2O_WM': 1.2,
        'H2O_CSF': 1.3,
        'METAB': 2.0}

    with open(tmp_path / 't1.json', 'w') as fp:
        json.dump(t1_dict, fp)

    t2_dict = {
        'H2O_GM': 0.1,
        'H2O_WM': 0.2,
        'H2O_CSF': 0.3,
        'METAB': 0.4}

    with open(tmp_path / 't2.json', 'w') as fp:
        json.dump(t2_dict, fp)

    subprocess.run([
        'fsl_mrs',
        '--data', data['metab'],
        '--basis', data['basis'],
        '--output', tmp_path / 'out',
        '--h2o', data['water'],
        '--metab_groups', 'Mac',
        '--TE', '11',
        '--tissue_frac', '0.45', '0.45', '0.1',
        '--report',
        '--overwrite',
        '--combine', 'Cr', 'PCr',
        '--t1-values', tmp_path / 't1.json',
        '--t2-values', tmp_path / 't2.json'])

    q_info = pd.read_csv(
        tmp_path / 'out' / 'quantification_info.csv',
        index_col=0)

    assert q_info.loc['GM', 'Water T2 (ms)'] / 1000 == t2_dict['H2O_GM']
    assert q_info.loc['WM', 'Water T2 (ms)'] / 1000 == t2_dict['H2O_WM']
    assert q_info.loc['GM', 'Metabolite T2 (ms)'] / 1000 == t2_dict['METAB']

    assert q_info.loc['GM', 'Water T1 (s)'] == t1_dict['H2O_GM']
    assert q_info.loc['WM', 'Water T1 (s)'] == t1_dict['H2O_WM']
    assert q_info.loc['GM', 'Metabolite T1 (s)'] == t1_dict['METAB']

    q_info['Water T1 (s)'] *= 2
    q_info['Water T2 (ms)'] *= 2
    q_info['Metabolite T1 (s)'] *= 2
    q_info['Metabolite T2 (ms)'] *= 2

    print(q_info)

    q_info.to_csv(tmp_path / 'modified_quantification_info.csv')

    subprocess.run([
        'fsl_mrs',
        '--data', data['metab'],
        '--basis', data['basis'],
        '--output', tmp_path / 'out2',
        '--h2o', data['water'],
        '--metab_groups', 'Mac',
        '--TE', '11',
        '--tissue_frac', tmp_path / 'modified_quantification_info.csv',
        '--report',
        '--overwrite',
        '--combine', 'Cr', 'PCr',
        '--t1-values', tmp_path / 'modified_quantification_info.csv',
        '--t2-values', tmp_path / 'modified_quantification_info.csv'])

    q_info2 = pd.read_csv(
        tmp_path / 'out2' / 'quantification_info.csv',
        index_col=0)

    assert q_info2.equals(q_info)


def test_baseline_options(tmp_path):
    # Default
    subprocess.check_call(['fsl_mrs',
                           '--data', data['metab'],
                           '--basis', data['basis'],
                           '--output', tmp_path / 'default',
                           '--overwrite',
                           '--combine', 'Cr', 'PCr',
                           '--report'])

    assert (tmp_path / 'default' / 'report.html').is_file()

    # Polynomial
    subprocess.check_call(['fsl_mrs',
                           '--data', data['metab'],
                           '--basis', data['basis'],
                           '--output', tmp_path / 'poly1',
                           '--metab_groups', 'Mac',
                           '--overwrite',
                           '--combine', 'Cr', 'PCr',
                           '--report',
                           '--baseline', 'poly, 1'])

    assert (tmp_path / 'poly1' / 'report.html').is_file()

    # Spline ed
    subprocess.check_call(['fsl_mrs',
                           '--data', data['metab'],
                           '--basis', data['basis'],
                           '--output', tmp_path / 'spline_ed',
                           '--metab_groups', 'Mac',
                           '--overwrite',
                           '--combine', 'Cr', 'PCr',
                           '--report',
                           '--baseline', 'spline, 5'])

    assert (tmp_path / 'spline_ed' / 'report.html').is_file()

    # Spline str
    subprocess.check_call(['fsl_mrs',
                           '--data', data['metab'],
                           '--basis', data['basis'],
                           '--output', tmp_path / 'spline_str',
                           '--metab_groups', 'Mac',
                           '--overwrite',
                           '--combine', 'Cr', 'PCr',
                           '--report',
                           '--baseline', 'spline, moderate'])

    assert (tmp_path / 'spline_str' / 'report.html').is_file()

    # disabled
    subprocess.check_call(['fsl_mrs',
                           '--data', data['metab'],
                           '--basis', data['basis'],
                           '--output', tmp_path / 'off',
                           '--metab_groups', 'Mac',
                           '--overwrite',
                           '--combine', 'Cr', 'PCr',
                           '--report',
                           '--baseline', 'off'])

    assert (tmp_path / 'off' / 'report.html').is_file()

    # legacy
    subprocess.check_call(['fsl_mrs',
                           '--data', data['metab'],
                           '--basis', data['basis'],
                           '--output', tmp_path / 'legacy',
                           '--metab_groups', 'Mac',
                           '--overwrite',
                           '--combine', 'Cr', 'PCr',
                           '--report',
                           '--baseline_order', '1'])

    assert (tmp_path / 'legacy' / 'report.html').is_file()


def test_fsl_mrs_with_spectrum_output(tmp_path):

    subprocess.check_call(['fsl_mrs',
                           '--data', data['metab'],
                           '--basis', data['basis'],
                           '--output', tmp_path,
                           '--h2o', data['water'],
                           '--TE', '11',
                           '--metab_groups', 'Mac',
                           '--tissue_frac', '0.45', '0.45', '0.1',
                           '--overwrite',
                           '--combine', 'Cr', 'PCr',
                           '--report',
                           '--filename', 'test',
                           '--export_baseline',
                           '--export_no_baseline',
                           '--export_separate'])

    assert (tmp_path / 'report.html').is_file()
    assert (tmp_path / 'summary.csv').is_file()
    assert (tmp_path / 'concentrations.csv').is_file()
    assert (tmp_path / 'qc.csv').is_file()
    assert (tmp_path / 'all_parameters.csv').is_file()
    assert (tmp_path / 'options.txt').is_file()
    assert (tmp_path / 'data.nii.gz').is_file()
    assert (tmp_path / 'basis').is_dir()
    assert (tmp_path / 'h2o.nii.gz').is_file()
    assert (tmp_path / 'quantification_info.csv').is_file()
    assert (tmp_path / 'test.nii.gz').is_file()
    assert (tmp_path / 'test_baseline.nii.gz').is_file()
    assert (tmp_path / 'test_no_baseline.nii.gz').is_file()
    assert (tmp_path / 'test_NAA.nii.gz').is_file()
    assert (tmp_path / 'test_Cr.nii.gz').is_file()
