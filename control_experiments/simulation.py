"""One reliable, zero-delay loop shared by both sampling experiments."""
from time import perf_counter, perf_counter_ns
import numpy as np
from .model import SETTINGS, FixedLQR, KalmanEstimate, make_model, rk4_interval
from .plant import CartPole
from .policies import SamplingPolicy
from .features import SemanticFeatures
from .disturbances import generate_forcing, forcing_hash, recovery_metrics, RECOVERY_END


def run_trial(sampling_config, seed, condition, scales=None, channel='lossless',
              record=False, timing=False, forcing=None, diagnostic_scales=None):
    if channel != 'lossless':
        raise ValueError('The primary study uses reliable links only.')
    started = perf_counter()
    sampling = SamplingPolicy(sampling_config, scales or {})
    model = make_model()
    observer = KalmanEstimate()
    controller = FixedLQR()
    plant = CartPole(**SETTINGS.plant_parameters())
    forces = generate_forcing(condition, tuple(seed)) if forcing is None else np.asarray(forcing)
    if forces.shape != (2000,):
        raise ValueError('A twenty-second force trace is required.')
    noise = np.random.default_rng(seed[0]).normal(size=(2000, 2)) * model.noise_stds
    state = np.array([0., 0., np.deg2rad(1.), 0.])
    held_force = 0.
    last_received = None
    reports = 0
    state_cost = input_cost = angle_square = position_square = 0.
    estimation_angle_square = estimation_position_square = 0.
    peak_angle = peak_position = saturation_seconds = 0.
    recovery_state_cost = recovery_input_cost = 0.
    states = []
    diagnostic = SemanticFeatures(('amplitude_uniform', 'stage_cost')) if diagnostic_scales else None
    distance_sum = distance_duration = 0.
    trace = {name: [] for name in ('true_state', 'estimate', 'covariance_diagonal',
        'applied_force', 'unclipped_force', 'disturbance', 'attempt', 'success',
        'period', 'score', 'measurement', 'common_distance')}
    decision_times, auxiliary_times = [], []
    failure = None
    for step in range(2000):
        states.append(state.copy())
        before = perf_counter_ns() if timing else 0
        if step:
            observer.predict(held_force)
            sampling.predict(held_force)
        sampling.guard(step, last_received)
        acquired = sampling.clock.due(step)
        measurement = np.full(2, np.nan)
        if acquired:
            sampling.clock.acquire(step)
            reports += 1
            measurement = model.observation @ state + noise[step]
            observer.correct(measurement)
            sampling.receive(step, measurement)
            last_received = step
        if timing:
            auxiliary_times.append(perf_counter_ns() - before)
        raw_force = controller.compute_force(observer.state_estimate)
        held_force = float(np.clip(raw_force, -model.force_limit, model.force_limit))
        before = perf_counter_ns() if timing else 0
        sampling.select(step, acquired, last_received, observer, controller, held_force)
        if timing and (sampling.kind == 'B' or acquired) and sampling.kind != 'fixed' and sampling.kind != 'fixed_startup':
            decision_times.append(perf_counter_ns() - before)
        distance = np.nan
        if diagnostic is not None:
            values = diagnostic.update(step * .01, observer.state_estimate,
                                       observer.error_covariance, held_force)
            distance = float(np.sqrt(.5 * (values['amplitude_uniform'] / diagnostic_scales['amplitude_uniform'])**2
                + .5 * (values['stage_cost'] / diagnostic_scales['stage_cost'])**2))
        if record:
            for name, value in (
                ('true_state', state.copy()), ('estimate', observer.state_estimate.copy()),
                ('covariance_diagonal', np.diag(observer.error_covariance).copy()),
                ('applied_force', held_force), ('unclipped_force', raw_force),
                ('disturbance', forces[step]), ('attempt', acquired), ('success', acquired),
                ('period', sampling.clock.period), ('score', sampling.score),
                ('measurement', measurement.copy()), ('common_distance', distance)):
                trace[name].append(value)
        error = state - observer.state_estimate
        peak_position = max(peak_position, abs(float(state[0])))
        peak_angle = max(peak_angle, abs(float(state[2])))
        state, cost_state, cost_input, angle_energy, position_energy, failure, substeps = rk4_interval(
            plant, state, held_force, forces[step])
        interval = substeps * .001
        estimation_angle_square += interval * error[2]**2
        estimation_position_square += interval * error[0]**2
        saturation_seconds += interval * (abs(raw_force) > model.force_limit)
        if diagnostic is not None and step >= 35:
            distance_sum += interval * distance
            distance_duration += interval
        if step >= RECOVERY_END:
            recovery_state_cost += cost_state
            recovery_input_cost += cost_input
        state_cost += cost_state
        input_cost += cost_input
        angle_square += angle_energy
        position_square += position_energy
        if failure:
            break
    duration = step * .01 + substeps * .001
    peak_position = max(peak_position, abs(float(state[0])))
    peak_angle = max(peak_angle, abs(float(state[2])))
    completed = failure is None
    instructions = len(sampling.instructions)
    metrics = dict(outcome='completed' if completed else 'failed', failure_reason=failure,
        duration=duration, control_cost=state_cost + input_cost if completed else None,
        state_cost=state_cost if completed else None, input_cost=input_cost if completed else None,
        partial_cost=state_cost + input_cost,
        theta_rms=float(np.sqrt(angle_square / duration)) if completed else None,
        position_rms=float(np.sqrt(position_square / duration)) if completed else None,
        angle_estimation_rms=float(np.sqrt(estimation_angle_square / duration)) if completed else None,
        position_estimation_rms=float(np.sqrt(estimation_position_square / duration)) if completed else None,
        peak_angle=peak_angle, peak_position=peak_position, saturation_seconds=saturation_seconds,
        measurement_attempts=reports, measurement_successes=reports, rate_instructions=instructions,
        sensor_controller_transmissions=reports + instructions, actuator_commands=step + 1,
        silence_guards=sum(item[3] == 'silence_guard' for item in sampling.instructions),
        mean_common_distance=distance_sum / distance_duration if completed and distance_duration else None,
        distortion_interval_seconds=[.35, 20.] if completed else None,
        forcing_sha256=forcing_hash(forces), wall_seconds=perf_counter() - started)
    if condition == 'recovery':
        metrics.update(recovery_metrics(states, completed))
        metrics['recovery_cost'] = recovery_state_cost + recovery_input_cost if completed else None
    return dict(metrics=metrics, trace=trace, instructions=sampling.instructions,
        final_state=state, timing_ns=dict(sampling=decision_times, auxiliary=auxiliary_times))
