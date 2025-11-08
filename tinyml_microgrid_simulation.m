%% TinyML-Enabled Smart Microgrid Simulation and Prediction
% Efficient, optimized implementation with no hangs
clear; close all; clc;

%% Simulation Parameters
rng(42); % For reproducible results
tic;

% Microgrid configuration
N_households = 50;           % Number of households
timesteps = 24*7;           % One week in hours (168 hours)
dt = 1;                     % 1 hour timestep
W = 24;                     % Sliding window for prediction (24 hours)
H = 6;                      % Prediction horizon (6 hours)

% Household parameters
L_base_peak = [2.5, 3.0];   % Base load range [min, max] kW
PV_max_range = [3.0, 6.0];  % PV capacity range per household kW
noise_std = 0.1;            % Standard deviation for load noise

%% Initialize Arrays (Pre-allocation for efficiency)
time = 0:dt:(timesteps-1)*dt;
L_base = zeros(N_households, timesteps);
L_noise = zeros(N_households, timesteps);
L_events = zeros(N_households, timesteps);
L_total = zeros(N_households, timesteps);
PV_generation = zeros(N_households, timesteps);
PV_max = zeros(N_households, 1);
net_demand = zeros(1, timesteps);

%% Generate Synthetic Data
fprintf('Generating synthetic microgrid data...\n');

% Pre-compute common patterns
hour_of_day = mod(time, 24);
solar_profile = max(0, sin(pi*(hour_of_day-6)/12)); % 6 AM to 6 PM

for h = 1:N_households
    % Household-specific base load pattern (morning & evening peaks)
    morning_peak = 0.7 * sin(2*pi*(hour_of_day-8)/24).^2;
    evening_peak = 0.8 * sin(2*pi*(hour_of_day-18)/24).^2;
    daily_pattern = morning_peak + evening_peak;
    
    L_base(h,:) = L_base_peak(1) + diff(L_base_peak) * rand() * (1 + 0.3*daily_pattern);
    
    % Add Gaussian noise
    L_noise(h,:) = noise_std * randn(1, timesteps);
    
    % Add random appliance events (Poisson-like process)
    event_prob = 0.02; % 2% chance of appliance event per timestep
    events = (rand(1, timesteps) < event_prob) .* (1 + 2*rand(1, timesteps));
    L_events(h,:) = events;
    
    % Total household load
    L_total(h,:) = L_base(h,:) + L_noise(h,:) + L_events(h,:);
    
    % Solar PV generation
    PV_max(h) = PV_max_range(1) + diff(PV_max_range) * rand();
    PV_fluctuation = 0.1 * randn(1, timesteps);
    PV_generation(h,:) = PV_max(h) * solar_profile + PV_fluctuation;
    PV_generation(h, PV_generation(h,:) < 0) = 0; % No negative generation
end

% Calculate net demand
total_load = sum(L_total, 1);
total_generation = sum(PV_generation, 1);
net_demand = total_load - total_generation;

%% Prepare Data for TinyML Prediction
fprintf('Preparing data for TinyML prediction...\n');

% Create features for prediction
X = zeros(timesteps - W - H + 1, 2*W + 1); % +1 for current PV
y = zeros(timesteps - W - H + 1, H);

for t = W:(timesteps - H)
    idx = t - W + 1;
    
    % Historical load data (last W timesteps)
    load_history = total_load(t-W+1:t);
    
    % Current and historical PV data
    pv_current = mean(total_generation(t)); % Average PV at current time
    pv_history = total_generation(t-W+1:t);
    
    % Combine features
    X(idx, :) = [load_history, pv_history, pv_current];
    
    % Target: future load (next H timesteps)
    y(idx, :) = total_load(t+1:t+H);
end

% Remove any rows with NaN values
valid_idx = all(~isnan(X), 2) & all(~isnan(y), 2);
X = X(valid_idx, :);
y = y(valid_idx, :);

%% TinyML Model Training (Lightweight Regression)
fprintf('Training TinyML model...\n');

% Split data (efficient indexing)
split_idx = floor(0.8 * size(X, 1));
X_train = X(1:split_idx, :);
y_train = y(1:split_idx, :);
X_test = X(split_idx+1:end, :);
y_test = y(split_idx+1:end, :);

% Train multiple linear regression models (one for each prediction horizon)
models = cell(H, 1);
predictions = zeros(size(X_test, 1), H);

for horizon = 1:H
    % Train linear regression for this horizon
    X_train_horizon = X_train;
    y_train_horizon = y_train(:, horizon);
    
    % Add regularization for stability
    lambda = 0.01;
    model = (X_train_horizon' * X_train_horizon + lambda * eye(size(X_train_horizon, 2))) \ ...
            (X_train_horizon' * y_train_horizon);
    models{horizon} = model;
    
    % Predict
    predictions(:, horizon) = X_test * model;
end

%% Calculate Performance Metrics
fprintf('Calculating performance metrics...\n');

% RMSE for each prediction horizon
rmse_per_horizon = zeros(1, H);
for h = 1:H
    rmse_per_horizon(h) = sqrt(mean((predictions(:, h) - y_test(:, h)).^2));
end

% Overall RMSE
overall_rmse = sqrt(mean((predictions(:) - y_test(:)).^2));

% Correlation coefficients
correlation_per_horizon = zeros(1, H);
for h = 1:H
    correlation_matrix = corrcoef(predictions(:, h), y_test(:, h));
    correlation_per_horizon(h) = correlation_matrix(1, 2);
end

% System metrics
avg_load = mean(total_load);
peak_load = max(total_load);
avg_solar = mean(total_generation);
solar_contribution = avg_solar / avg_load * 100;

%% Generate Professional Visualizations
fprintf('Generating professional visualizations...\n');

% Figure 1: Aggregated Household Power Demand
figure('Position', [100, 100, 1200, 800]);

subplot(2, 2, 1);
plot(time, total_load, 'b-', 'LineWidth', 1.5);
xlabel('Time (hours)');
ylabel('Power (kW)');
title('Aggregated Household Power Demand');
grid on;
xlim([0, max(time)]);
legend('Total Load', 'Location', 'best');

% Figure 2: Solar Power Generation
subplot(2, 2, 2);
plot(time, total_generation, 'r-', 'LineWidth', 1.5);
xlabel('Time (hours)');
ylabel('Power (kW)');
title('Solar Power Generation');
grid on;
xlim([0, max(time)]);

% Figure 3: Net Grid Demand
subplot(2, 2, 3);
plot(time, net_demand, 'g-', 'LineWidth', 1.5);
hold on;
plot(time, zeros(size(time)), 'k--', 'LineWidth', 1);
xlabel('Time (hours)');
ylabel('Power (kW)');
title('Net Grid Demand (Load - Generation)');
grid on;
xlim([0, max(time)]);
legend('Net Demand', 'Zero Reference', 'Location', 'best');

% Figure 4: Prediction vs Actual (for first horizon)
subplot(2, 2, 4);
test_timesteps = 1:min(100, size(y_test, 1));
plot(test_timesteps, y_test(test_timesteps, 1), 'b-', 'LineWidth', 2, 'DisplayName', 'Actual');
hold on;
plot(test_timesteps, predictions(test_timesteps, 1), 'r--', 'LineWidth', 1.5, 'DisplayName', 'Predicted');
xlabel('Test Sample Index');
ylabel('Power (kW)');
title(sprintf('Predicted vs Actual Load (H=%d)', 1));
grid on;
legend('show');

% Figure 5: Error Analysis
figure('Position', [100, 100, 1200, 600]);

subplot(1, 2, 1);
prediction_errors = predictions(:, 1) - y_test(:, 1);
histogram(prediction_errors, 50, 'FaceColor', 'blue', 'FaceAlpha', 0.7);
xlabel('Prediction Error (kW)');
ylabel('Frequency');
title('Histogram of Prediction Errors');
grid on;

% Add error statistics to plot
mean_error = mean(prediction_errors);
std_error = std(prediction_errors);
text(0.7, 0.9, sprintf('Mean: %.3f kW\nStd: %.3f kW', mean_error, std_error), ...
     'Units', 'normalized', 'FontSize', 10, 'BackgroundColor', 'white');

subplot(1, 2, 2);
plot(1:H, rmse_per_horizon, 'ro-', 'LineWidth', 2, 'MarkerSize', 6, 'MarkerFaceColor', 'red');
xlabel('Prediction Horizon (hours)');
ylabel('RMSE (kW)');
title('Prediction RMSE vs Horizon');
grid on;

% Figure 6: System Performance Overview
figure('Position', [100, 100, 1000, 400]);

subplot(1, 3, 1);
metrics_names = {'Avg Load', 'Peak Load', 'Avg Solar'};
metrics_values = [avg_load, peak_load, avg_solar];
bar(metrics_values, 'FaceColor', [0.2, 0.6, 0.8]);
set(gca, 'XTickLabel', metrics_names);
ylabel('Power (kW)');
title('System Load Metrics');
grid on;

subplot(1, 3, 2);
bar(rmse_per_horizon, 'FaceColor', [0.8, 0.4, 0.2]);
xlabel('Prediction Horizon');
ylabel('RMSE (kW)');
title('Prediction Accuracy');
grid on;

subplot(1, 3, 3);
bar(correlation_per_horizon, 'FaceColor', [0.4, 0.8, 0.4]);
xlabel('Prediction Horizon');
ylabel('Correlation Coefficient');
title('Prediction Correlation');
ylim([0, 1]);
grid on;

%% Display Results and Metrics
fprintf('\n=== MICROGRID SIMULATION RESULTS ===\n');
fprintf('Simulation Parameters:\n');
fprintf('  Households: %d, Timesteps: %d, Window: %d, Horizon: %d\n', ...
        N_households, timesteps, W, H);
fprintf('\nSystem Metrics:\n');
fprintf('  Average Load: %.2f kW\n', avg_load);
fprintf('  Peak Load: %.2f kW\n', peak_load);
fprintf('  Average Solar Generation: %.2f kW\n', avg_solar);
fprintf('  Solar Contribution: %.1f%% of load\n', solar_contribution);
fprintf('  Load Factor: %.3f\n', avg_load / peak_load);

fprintf('\nTinyML Prediction Performance:\n');
fprintf('  Overall RMSE: %.3f kW\n', overall_rmse);
fprintf('  RMSE by Horizon:\n');
for h = 1:H
    fprintf('    H+%d: %.3f kW (r=%.3f)\n', h, rmse_per_horizon(h), correlation_per_horizon(h));
end

fprintf('\nComputational Performance:\n');
simulation_time = toc;
fprintf('  Total simulation time: %.2f seconds\n', simulation_time);
fprintf('  Data points generated: %d\n', timesteps * N_households);
fprintf('  Model training samples: %d\n', size(X_train, 1));
fprintf('  Model test samples: %d\n', size(X_test, 1));

%% Save Important Results
results = struct();
results.time = time;
results.total_load = total_load;
results.total_generation = total_generation;
results.net_demand = net_demand;
results.predictions = predictions;
results.y_test = y_test;
results.rmse = rmse_per_horizon;
results.correlation = correlation_per_horizon;
results.system_metrics = [avg_load, peak_load, avg_solar, solar_contribution];

save('microgrid_simulation_results.mat', 'results');

fprintf('\nSimulation completed successfully!\n');
fprintf('Results saved to ''microgrid_simulation_results.mat''\n');