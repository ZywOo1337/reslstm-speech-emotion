function zcr_experiment
% 对 RAVDESS 录音及已知信号计算短时过零率。
root = fileparts(mfilename('fullpath'));
archivePath = fullfile(root, 'Audio_Speech_Actors_01-24.zip');
speechMember = 'Actor_01/03-01-01-01-01-01-01.wav';
[speech, sampleRate] = read_wav_from_zip(archivePath, speechMember);
speech = mean(speech, 2);

frameMs = 25;
hopMs = 10;
frameLength = round(sampleRate * frameMs / 1000);
hopLength = round(sampleRate * hopMs / 1000);
time = (0:2*sampleRate-1)' / sampleRate;
noise = RandStream('mt19937ar', 'Seed', 42);
signals = {zeros(size(time)); 0.5*sin(2*pi*200*time + 0.25); ...
    0.5*sin(2*pi*1000*time + 0.25); 0.1*randn(noise, size(time)); speech};
names = ["silence"; "sine_200_hz"; "sine_1000_hz"; "white_noise"; "ravdess_speech"];
expectedZcr = [0; 2*200/sampleRate; 2*1000/sampleRate; 0.5; NaN];

% 检查全零、交替符号和包含零值的三个可手算的帧。
assert(frame_features(zeros(4, 1), 4, 4, sampleRate).zero_crossings == 0);
assert(frame_features([-1; 1; -1; 1], 4, 4, sampleRate).zero_crossings == 3);
assert(frame_features([-1; 0; 1; 0; -1], 5, 5, sampleRate).zero_crossings == 2);

nSignals = numel(signals);
frameTables = cell(nSignals, 1);
nFrames = zeros(nSignals, 1);
meanZcr = zeros(nSignals, 1);
stdZcr = zeros(nSignals, 1);
for k = 1:nSignals
    features = frame_features(signals{k}, frameLength, hopLength, sampleRate);
    nFrames(k) = height(features);
    meanZcr(k) = mean(features.zcr);
    stdZcr(k) = std(features.zcr);
    frameTables{k} = addvars(features, repmat(names(k), nFrames(k), 1), ...
        'Before', 1, 'NewVariableNames', 'signal');
end
assert(all(frameTables{1}.zcr == 0), 'The digital silence must have zero ZCR.');
for k = 2:3
    assert(all(abs(frameTables{k}.zcr - expectedZcr(k)) <= 1/(frameLength-1)), ...
        'A sine frame differs from theory by more than one crossing.');
end
assert(abs(meanZcr(4) - expectedZcr(4)) < 0.01, 'White-noise mean ZCR is outside tolerance.');

summary = table(names, repmat(sampleRate, nSignals, 1), ...
    repmat(frameLength, nSignals, 1), repmat(hopLength, nSignals, 1), ...
    nFrames, meanZcr, stdZcr, expectedZcr, [""; ""; ""; ""; string(speechMember)], ...
    'VariableNames', {'signal', 'sample_rate_hz', 'frame_length_samples', ...
    'hop_length_samples', 'frames', 'mean_zcr', 'std_zcr', 'theoretical_zcr', 'zip_member'});
out = fullfile(root, 'results', 'zcr');
if ~isfolder(out)
    mkdir(out);
end
writetable(vertcat(frameTables{:}), fullfile(out, 'zcr_frames.csv'));
writetable(summary, fullfile(out, 'zcr_summary.csv'));
plot_results(speech, sampleRate, frameMs, hopMs, frameTables{end}, meanZcr(1:4), out);
disp(summary(:, {'signal', 'frames', 'mean_zcr', 'std_zcr', 'theoretical_zcr'}));
fprintf('Results: %s\n', out);
end

function features = frame_features(signal, frameLength, hopLength, sampleRate)
starts = 1:hopLength:(numel(signal) - frameLength + 1);
frames = signal((0:frameLength-1)' + starts);
% 零值归为非负。只统计每个完整帧内相邻采样点的符号变化。
negative = frames < 0;
crossings = sum(negative(1:end-1, :) ~= negative(2:end, :), 1)';
zcr = crossings / (frameLength - 1);
rmsAmplitude = sqrt(mean(frames.^2, 1))';
starts = (starts' - 1) / sampleRate;
centers = starts + (frameLength - 1) / (2 * sampleRate);
features = table(starts, centers, crossings, zcr, rmsAmplitude, 'VariableNames', ...
    {'start_s', 'center_s', 'zero_crossings', 'zcr', 'rms_amplitude'});
end

function [audio, sampleRate] = read_wav_from_zip(archivePath, member)
archive = javaObject('java.util.zip.ZipFile', archivePath);
closeArchive = onCleanup(@() archive.close());
entry = archive.getEntry(member);
assert(~isempty(entry), 'Recording %s was not found in the ZIP archive.', member);
stream = archive.getInputStream(entry);
closeStream = onCleanup(@() stream.close());
tempWav = [tempname, '.wav'];
tempFile = javaObject('java.io.File', tempWav);
deleteTemp = onCleanup(@() tempFile.delete());
javaMethod('copy', 'java.nio.file.Files', stream, tempFile.toPath(), ...
    javaArray('java.nio.file.CopyOption', 0));
[audio, sampleRate] = audioread(tempWav);
end

function plot_results(speech, sampleRate, frameMs, hopMs, frames, controlMeans, out)
fig = figure('Visible', 'off', 'Color', 'white', 'Position', [100, 100, 1320, 730], ...
    'DefaultAxesFontName', 'Microsoft YaHei', 'DefaultTextFontName', 'Microsoft YaHei', ...
    'DefaultAxesFontSize', 12, 'DefaultAxesBox', 'off');
closeFigure = onCleanup(@() close(fig));
layout = tiledlayout(fig, 3, 3, 'Padding', 'compact', 'TileSpacing', 'compact');
title(layout, '短时过零率实验', 'FontSize', 22, 'FontWeight', 'bold');
subtitle(layout, sprintf('%.0f kHz 采样  |  %d ms 帧长  |  %d ms 帧移', ...
    sampleRate/1000, frameMs, hopMs), 'FontSize', 13);

waveAx = nexttile(layout, 1, [1, 2]);
plot(waveAx, (0:numel(speech)-1)/sampleRate, speech, 'Color', [0.15 0.30 0.51]);
title(waveAx, '真实语音波形', 'FontWeight', 'bold');
ylabel(waveAx, '幅值');

rmsAx = nexttile(layout, 4, [1, 2]);
rmsDb = 20 * log10(max(frames.rms_amplitude, 1e-6));
plot(rmsAx, frames.center_s, rmsDb, 'Color', [0.08 0.46 0.48], 'LineWidth', 1.4);
ylabel(rmsAx, '短时 RMS (dBFS)');

zcrAx = nexttile(layout, 7, [1, 2]);
plot(zcrAx, frames.center_s, frames.zcr, 'Color', [0.76 0.32 0.12], 'LineWidth', 1.4);
ylabel(zcrAx, '短时过零率');
xlabel(zcrAx, '时间 (s)');
linkaxes([waveAx rmsAx zcrAx], 'x');
xlim(zcrAx, [0, numel(speech)/sampleRate]);
for ax = [waveAx rmsAx zcrAx]
    grid(ax, 'on');
end
set([waveAx rmsAx], 'XTickLabel', []);

controlsAx = nexttile(layout, 3, [3, 1]);
bars = barh(controlsAx, 1:4, controlMeans, 0.62, 'FaceColor', 'flat', 'EdgeColor', 'none');
bars.CData = [0.63 0.68 0.73; 0.29 0.56 0.70; 0.20 0.46 0.64; 0.75 0.35 0.16];
controlsAx.YDir = 'reverse';
yticks(controlsAx, 1:4);
yticklabels(controlsAx, {'数字静音', '200 Hz 正弦波', '1 kHz 正弦波', '白噪声'});
xlim(controlsAx, [0, 0.63]);
controlsAx.XGrid = 'on';
title(controlsAx, '对照信号', 'FontWeight', 'bold');
xlabel(controlsAx, '平均短时过零率');
text(controlsAx, controlMeans + 0.014, (1:4)', compose('%.4f', controlMeans), ...
    'FontSize', 12, 'VerticalAlignment', 'middle');
exportgraphics(layout, fullfile(out, 'zcr_experiment.png'), 'Resolution', 180);
end
