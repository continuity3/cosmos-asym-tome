"""Spatial blank protection follow-up to completed real-input error studies."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from cosmos_error_ablation import (CosmosErrorAblation, configuration, pareto_configs,
    _accuracy, _timing, SCAN_WARMUPS, SCAN_SAMPLES)

EXTENSION_SOURCES = ('cosmos_semantic_oracle.py', 'cosmos_semantic_study.py',
    'cosmos_protected_oracle.py', 'cosmos_protected_study.py')


def protected_configuration(blank=49, proprio=196, wrist=49, logs=False,
                            preserve_current_residual=False):
    config = configuration(visual=49, lowdim=1, logs=logs,
        preserve_current_residual=preserve_current_residual)
    config['slot_tokens'].update({'0': blank, '1': proprio, '2': wrist})
    config['oracle_kind'] = 'protected_spatial'
    return config


def protected_matrix_v1():
    rows = []
    def add(identifier, config, purpose):
        rows.append(dict(config_id=identifier, config=config, diagnostic_purpose=purpose))
    for blank in (16, 49, 98, 196):
        add(f'P_blank{blank}_proprio_full', protected_configuration(blank),
            'Blank spatial resolution with current proprio intact; future proprio/value aggregate to one')
    for blank in (49, 98):
        config = configuration(visual=196, lowdim=196)
        config['slot_tokens']['0'] = blank; config['oracle_kind'] = 'protected_spatial'
        add(f'Q_only_blank{blank}', config, 'Isolate blank spatial compression with all eight other slots intact')
    for wrist in (98, 196):
        add(f'R_blank49_wrist{wrist}', protected_configuration(wrist=wrist),
            'Retain more current wrist detail with blank49 and current proprio intact')
    for logs in (False, True):
        for blank in (49, 196):
            add(f'S_blank{blank}_phase9_'+('logs_dense' if logs else 'native'),
                protected_configuration(blank=blank, proprio=9, logs=logs),
                'Keep nine current-proprio phases; isolate proportional attention correction at fixed spatial grouping')
    for blank in (49, 196):
        add(f'T_blank{blank}_current_residual',
            protected_configuration(blank=blank, preserve_current_residual=True),
            'Restore current visual entrance detail plus expanded compressed-region residual')
    return rows


def protected_matrix_v2():
    """Eight new spatial-proprio repairs and two same-run safe references."""
    rows = []
    def add(identifier, config, purpose):
        rows.append(dict(config_id=identifier, config=config, diagnostic_purpose=purpose))
    for proprio in (16, 49, 98):
        add(f'U_blank196_proprio{proprio}', protected_configuration(blank=196, proprio=proprio),
            'Protect all blank tokens; retain more spatial current-proprio detail instead of phase9')
    for proprio in (49, 98):
        add(f'V_blank196_proprio{proprio}_wrist98',
            protected_configuration(blank=196, proprio=proprio, wrist=98),
            'Protect current wrist detail with spatial current-proprio grouping')
    for proprio in (49, 98):
        add(f'W_blank196_proprio{proprio}_current_residual',
            protected_configuration(blank=196, proprio=proprio, preserve_current_residual=True),
            'Restore current visual entrance detail with spatial current-proprio grouping')
    add('X_blank196_proprio49_logs_dense', protected_configuration(blank=196, proprio=49, logs=True),
        'Compare log-mass correction against same-run U_blank196_proprio49')
    add('P_blank196_proprio_full', protected_configuration(blank=196),
        'Same-run reference: blank and current proprio fully protected')
    add('S_blank196_phase9_native', protected_configuration(blank=196, proprio=9),
        'Same-run reference: exact current-proprio phase9 with blank fully protected')
    return rows


def protected_matrix():
    """Final phase9/wrist interaction, plus a safe same-run reference."""
    rows = []
    for wrist in (49, 98):
        for logs in (False, True):
            rows.append(dict(config_id=f'Y_blank196_phase9_wrist{wrist}_'+('logs_dense' if logs else 'native'),
                config=protected_configuration(blank=196, proprio=9, wrist=wrist, logs=logs),
                diagnostic_purpose='Final interaction: keep all blank tokens, phase-preserve current proprio, vary wrist detail and proportional correction'))
    rows.append(dict(config_id='P_blank196_proprio_full', config=protected_configuration(blank=196),
        diagnostic_purpose='Same-run safe reference with blank/current-proprio fully intact and wrist49'))
    return rows


def select_protected_candidates(rows, baseline_action_only_ms, *, max_candidates=2,
                                accuracy_rmse_threshold=.05, accuracy_gripper_threshold=.05):
    if max_candidates not in (1, 2) or not rows or baseline_action_only_ms <= 0:
        raise ValueError('Require one or two candidates and measured short baseline')
    eligible = [row for row in rows if 1 - _timing(row) / baseline_action_only_ms >= .25]
    if eligible:
        pool = pareto_configs(eligible)
        chosen = sorted(pool, key=lambda r: (*_accuracy(r), _timing(r), r['config_id']))[:max_candidates]
        reason = 'First require measured short action-only reduction >=25%; then choose Pareto points by action RMSE, gripper MAE, latency and identifier'
        fallback = False
    else:
        # A clearly marked nearest-speed probe may be formally benchmarked;
        # never present it as satisfying the step-3 admission threshold.
        pool = pareto_configs(rows)
        chosen = sorted(pool, key=lambda r: (_timing(r), *_accuracy(r), r['config_id']))[:1]
        reason = 'No short-scan candidate reached >=25% action-only reduction; explicit one-candidate fallback picks the closest measured speed, then errors'
        fallback = True
    result = []
    for row in chosen:
        rmse, grip = _accuracy(row); latency = _timing(row)
        reduction = 1 - latency / baseline_action_only_ms
        result.append(dict(config_id=row['config_id'], config=copy.deepcopy(row['config']),
            selection_reason=reason, meets_speed_target=reduction >= .25,
            fallback_no_speed_eligible=fallback,
            measured_metrics=dict(action_rmse=rmse, gripper_mae=grip,
                action_only_mean_ms=latency, action_only_reduction_fraction=reduction,
                accuracy_filter_passed=rmse <= accuracy_rmse_threshold and grip <= accuracy_gripper_threshold,
                timing_scope='exploratory non-ABAB 3-warmup/5-sample action-only scan; formal paired benchmark required')))
    return result


def protected_proportional_assessment_v1(rows):
    comparisons = []
    for blank in (49, 196):
        none = next(r for r in rows if r['config_id'] == f'S_blank{blank}_phase9_native')
        logs = next(r for r in rows if r['config_id'] == f'S_blank{blank}_phase9_logs_dense')
        a, g = _accuracy(none); b, h = _accuracy(logs)
        relative = 1-b/a if a > 0 else 0.
        comparisons.append(dict(blank_tokens=blank, current_proprio_tokens=9,
            uncorrected_config_id=none['config_id'], corrected_config_id=logs['config_id'],
            uncorrected_action_rmse=a, corrected_action_rmse=b,
            uncorrected_gripper_mae=g, corrected_gripper_mae=h,
            relative_rmse_reduction=relative, gripper_mae_nonincreasing=h <= g,
            significant_error_reduction=relative >= .2 and h <= g))
    return dict(protected_phase9_pairs=comparisons,
        flex_condition_triggered=any(p['significant_error_reduction'] for p in comparisons),
        exploratory_significance_definition='At least 20 percent relative RMSE reduction and non-increasing gripper MAE within the identical protected spatial grouping; descriptive filter, not a statistical significance claim',
        flex_gpu_validation_completed=False,
        flex_status='condition_met_requires_separately_serialized_same_environment_validation'
            if any(p['significant_error_reduction'] for p in comparisons) else 'deferred_no_demonstrated_accuracy_benefit')


def protected_proportional_assessment_v2(rows):
    none = next(r for r in rows if r['config_id'] == 'U_blank196_proprio49')
    logs = next(r for r in rows if r['config_id'] == 'X_blank196_proprio49_logs_dense')
    a, g = _accuracy(none); b, h = _accuracy(logs)
    relative = 1-b/a if a > 0 else 0.
    triggered = relative >= .2 and h <= g
    comparison = dict(blank_tokens=196, current_proprio_tokens=49,
        uncorrected_config_id=none['config_id'], corrected_config_id=logs['config_id'],
        uncorrected_action_rmse=a, corrected_action_rmse=b,
        uncorrected_gripper_mae=g, corrected_gripper_mae=h,
        relative_rmse_reduction=relative, gripper_mae_nonincreasing=h <= g,
        significant_error_reduction=triggered)
    return dict(protected_refinement_pairs=[comparison], flex_condition_triggered=triggered,
        exploratory_significance_definition='At least 20 percent relative RMSE reduction and non-increasing gripper MAE within identical spatial-proprio grouping; descriptive filter, not a statistical significance claim',
        flex_gpu_validation_completed=False,
        flex_status='condition_met_requires_separately_serialized_same_environment_validation'
            if triggered else 'deferred_below_descriptive_filter')


def protected_proportional_assessment(rows):
    comparisons = []
    for wrist in (49, 98):
        prefix = f'Y_blank196_phase9_wrist{wrist}_'
        none = next(r for r in rows if r['config_id'] == prefix+'native')
        logs = next(r for r in rows if r['config_id'] == prefix+'logs_dense')
        a, g = _accuracy(none); b, h = _accuracy(logs)
        relative = 1-b/a if a > 0 else 0.
        comparisons.append(dict(blank_tokens=196, current_proprio_tokens=9, current_wrist_tokens=wrist,
            uncorrected_config_id=none['config_id'], corrected_config_id=logs['config_id'],
            uncorrected_action_rmse=a, corrected_action_rmse=b,
            uncorrected_gripper_mae=g, corrected_gripper_mae=h,
            relative_rmse_reduction=relative, gripper_mae_nonincreasing=h <= g,
            significant_error_reduction=relative >= .2 and h <= g))
    triggered = any(p['significant_error_reduction'] for p in comparisons)
    return dict(protected_wrist_pairs=comparisons, flex_condition_triggered=triggered,
        exploratory_significance_definition='At least 20 percent relative RMSE reduction and non-increasing gripper MAE at identical phase9/wrist grouping; descriptive filter, not a statistical significance claim',
        flex_gpu_validation_completed=False,
        flex_status='condition_met_requires_separately_serialized_same_environment_validation'
            if triggered else 'deferred_below_descriptive_filter')


class CosmosProtectedStudy(CosmosErrorAblation):
    def __init__(self, *args, exploratory_scan=None, semantic_scan=None, protected_scan=None, refinement_scan=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.exploratory_scan = Path(exploratory_scan) if exploratory_scan is not None else None
        self.semantic_scan = Path(semantic_scan) if semantic_scan is not None else None
        self.protected_scan = Path(protected_scan) if protected_scan is not None else None
        self.refinement_scan = Path(refinement_scan) if refinement_scan is not None else None
        self.document['variant'] = 'protected_wrist_final_v3'
        self.document['extension_source_sha256'] = {name: hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
            for name in EXTENSION_SOURCES}
        self.document['selection_policy'] = dict(
            required_short_action_only_reduction=.25, speed_filter_before_pareto=True,
            admitted_rank=['action_rmse', 'gripper_mae', 'action_only_mean_ms', 'config_id'],
            max_candidates=self.max_candidates,
            fallback='If no configuration reaches the speed threshold: select one Pareto point by fastest action-only mean, then action RMSE, gripper MAE and config_id; mark fallback explicitly',
            accuracy_threshold_is_label_not_admission=True, formal_abab_required=True)

    def progress(self, kind, **data):
        if 'source_sha256' in self.document:
            self.document['source_sha256'].update(self.document['extension_source_sha256'])
        return super().progress(kind, **data)

    def _plan(self, config):
        from cosmos_protected_oracle import make_protected_oracle
        plan = make_protected_oracle(self.net, config).prepare(full_rope=self.full_rope)
        plan.prime_attention()
        return plan

    def _benchmark(self, original, args, kwargs):
        scan = json.loads(self.scan_report.read_bytes())
        if scan.get('variant') != self.document['variant']:
            raise ValueError('Protected benchmark requires this completed protected scan')
        for key in ('original_ablation_scan_source', 'semantic_scan_source', 'protected_scan_source', 'refinement_scan_source',
                    'blank_spatial_source_finding', 'selection_policy', 'speed_eligible_config_ids',
                    'selection_fallback_no_speed_eligible', 'proportional_attention_assessment'):
            self.document[key] = copy.deepcopy(scan[key])
        if scan['extension_source_sha256'] != self.document['extension_source_sha256']:
            raise ValueError('Protected or inherited semantic source changed after selection')
        for name, digest in self.document['extension_source_sha256'].items():
            if scan['source_sha256'].get(name) != digest:
                raise ValueError('Protected source identity mismatch: '+name)
        return super()._benchmark(original, args, kwargs)

    def _scan(self, original, args, kwargs):
        evidence = []
        for path, key, expected_variant in ((self.exploratory_scan, 'original_ablation_scan_source', None),
                (self.semantic_scan, 'semantic_scan_source', 'semantic_phase_recovery_v1'),
                (self.protected_scan, 'protected_scan_source', 'protected_blank_recovery_v1'),
                (self.refinement_scan, 'refinement_scan_source', 'protected_blank_refinement_v2')):
            if path is None:
                raise ValueError('Complete original A–G, semantic, protected-v1 and refinement-v2 scans are required')
            raw = path.read_bytes(); source = json.loads(raw)
            if source.get('status') != 'scan_completed' or source.get('phase') != 'scan' or \
                    source['input']['sha256'] != self.input_sha256 or source.get('variant') != expected_variant:
                raise ValueError('Completed preceding study with the identical actual input is required')
            self.document[key] = dict(path=str(path), run_id=source['run_id'], attempt_id=source['attempt_id'],
                sha256=hashlib.sha256(raw).hexdigest(), input_sha256=source['input']['sha256'])
            if key in ('protected_scan_source', 'refinement_scan_source'):
                current_core = self.document['extension_source_sha256']['cosmos_protected_oracle.py']
                if source['source_sha256'].get('cosmos_protected_oracle.py') != current_core:
                    raise ValueError('Protected core differs from a completed protected study')
            evidence.append((path, raw))
        self.document['blank_spatial_source_finding'] = dict(
            source='Completed same-input original, semantic, protected-v1 and refinement-v2 scans; observed blank/proprio sensitivity',
            hypothesis='Final five configurations: retain all blank tokens and test phase9 current proprio with wrist49/98, native/log-mass correction, against full-proprio reference',
            original_sources_preserved=True, task_quality_claim=False)
        matrix = protected_matrix()
        self.document['planned_timed_calls'] = (len(matrix)+1)*2*(SCAN_WARMUPS+SCAN_SAMPLES)
        self.document['baseline_short_measurements'] = self._short_measurements('baseline', None, original, args, kwargs)
        for row in matrix:
            self.document['configurations'].append(row)
            self.progress('cosmos_protected_config_started', config_id=row['config_id'])
            plan = self._validate_config(row, original, args, kwargs)
            row['short_measurements'] = self._short_measurements(row['config_id'], plan, original, args, kwargs)
            base = self.document['baseline_short_measurements']
            row['exploratory_reduction'] = dict(
                pure_dit=1-row['short_measurements']['pure_dit_profile']['pure_dit_statistics']['mean_ms']/base['pure_dit_profile']['pure_dit_statistics']['mean_ms'],
                action_only=1-_timing(row)/base['action_only']['wall_statistics']['mean_ms'],
                paired_abab=False, formal_speed_claim=False)
            row['status'] = 'scan_completed'
            self.progress('cosmos_protected_config_completed', config_id=row['config_id'])
        rows = self.document['configurations']
        baseline = self.document['baseline_short_measurements']['action_only']['wall_statistics']['mean_ms']
        eligible = [r for r in rows if 1-_timing(r)/baseline >= .25]
        self.document['speed_eligible_config_ids'] = [r['config_id'] for r in eligible]
        self.document['selection_fallback_no_speed_eligible'] = not eligible
        self.document['pareto_config_ids'] = [r['config_id'] for r in pareto_configs(rows)]
        self.document['speed_filtered_pareto_config_ids'] = [r['config_id'] for r in pareto_configs(eligible)] if eligible else []
        filt = self.document['accuracy_filter']
        self.document['selected_configs'] = select_protected_candidates(rows, baseline,
            max_candidates=self.max_candidates, accuracy_rmse_threshold=filt['action_rmse_max'],
            accuracy_gripper_threshold=filt['gripper_mae_max'])
        self.document['selection_is_provisional_short_scan'] = True
        self.document['accuracy_filter_any_passed'] = any(r['measured_metrics']['accuracy_filter_passed']
            for r in self.document['selected_configs'])
        self.document['proportional_attention_assessment'] = protected_proportional_assessment(rows)
        for path, raw in evidence:
            if path.read_bytes() != raw:
                raise RuntimeError('A preceding immutable scan changed during the protected study')
