<script lang="ts">
	import { onDestroy, onMount } from 'svelte';
	import * as Card from '#lib/components/ui/card/index.js';
	import * as Dialog from '#lib/components/ui/dialog/index.js';
	import * as Empty from '#lib/components/ui/empty/index.js';
	import * as Table from '#lib/components/ui/table/index.js';
	import * as ToggleGroup from '#lib/components/ui/toggle-group/index.js';
	import { Badge } from '#lib/components/ui/badge/index.js';
	import { Button } from '#lib/components/ui/button/index.js';
	import { Progress } from '#lib/components/ui/progress/index.js';
	import { Separator } from '#lib/components/ui/separator/index.js';
	import { Slider } from '#lib/components/ui/slider/index.js';
	import { Switch } from '#lib/components/ui/switch/index.js';

	import { toggleMode } from 'mode-watcher';
	import { toast } from 'svelte-sonner';

	import ArrowDownIcon from '@lucide/svelte/icons/arrow-down';
	import ArrowLeftIcon from '@lucide/svelte/icons/arrow-left';
	import ArrowRightIcon from '@lucide/svelte/icons/arrow-right';
	import ArrowUpIcon from '@lucide/svelte/icons/arrow-up';
	import BatteryIcon from '@lucide/svelte/icons/battery';
	import CableIcon from '@lucide/svelte/icons/cable';
	import CameraIcon from '@lucide/svelte/icons/camera';
	import ChevronDownIcon from '@lucide/svelte/icons/chevron-down';
	import ChevronUpIcon from '@lucide/svelte/icons/chevron-up';
	import CompassIcon from '@lucide/svelte/icons/compass';
	import GaugeIcon from '@lucide/svelte/icons/gauge';
	import ImageOffIcon from '@lucide/svelte/icons/image-off';
	import LightbulbIcon from '@lucide/svelte/icons/lightbulb';
	import LoaderCircleIcon from '@lucide/svelte/icons/loader-circle';
	import MoonIcon from '@lucide/svelte/icons/moon';
	import OctagonAlertIcon from '@lucide/svelte/icons/octagon-alert';
	import PlayIcon from '@lucide/svelte/icons/play';
	import RefreshCwIcon from '@lucide/svelte/icons/refresh-cw';
	import ScanEyeIcon from '@lucide/svelte/icons/scan-eye';
	import SquareIcon from '@lucide/svelte/icons/square';
	import SunIcon from '@lucide/svelte/icons/sun';
	import ThermometerIcon from '@lucide/svelte/icons/thermometer';
	import UploadIcon from '@lucide/svelte/icons/upload';
	import VideoIcon from '@lucide/svelte/icons/video';
	import VideoOffIcon from '@lucide/svelte/icons/video-off';
	import WavesIcon from '@lucide/svelte/icons/waves';
	import XIcon from '@lucide/svelte/icons/x';

	const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? 'http://127.0.0.1:8000').replace(
		/\/$/,
		''
	);

	type MoveCommand = 'IDLE' | 'FORWARD' | 'BACKWARD' | 'LEFT' | 'RIGHT' | 'UP' | 'DOWN';
	type FeedMode = 'raw' | 'enhanced';

	type ApiHistoryRecord = {
		id: number;
		timestamp: string;
		object_name: string;
		confidence: number;
		image_filename: string;
		annotated_image_filename: string | null;
	};

	type ApiHistoryResponse = {
		total: number;
		limit: number;
		offset: number;
		records: ApiHistoryRecord[];
	};

	type ApiDetection = {
		class_id: number;
		class_name: string;
		confidence: number;
		bbox: {
			x1: number;
			y1: number;
			x2: number;
			y2: number;
		};
	};

	type ApiDetectionResponse = {
		filename: string;
		image_width: number;
		image_height: number;
		confidence_threshold: number;
		device: string;
		detection_count: number;
		detections: ApiDetection[];
		annotated_image_filename: string;
		annotated_image_url: string;
	};

	// Machine state
	let machineRunning = $state(false);
	let activeCommand = $state<MoveCommand>('IDLE');
	let speedPercent = $state(50);
	let lightsOn = $state(false);

	// Camera & live detection state
	const LIVE_DETECT_INTERVAL_MS = 900;
	const LIVE_CAPTURE_MAX_WIDTH = 640;
	let cameraOn = $state(false);
	let cameraError = $state<string | null>(null);
	let liveDetectError = $state<string | null>(null);
	let liveAnnotatedUrl = $state<string | null>(null);
	let liveDetections = $state<ApiDetection[]>([]);
	let liveFrameBusy = $state(false);
	let liveUpdatedAt = $state<string | null>(null);
	let feedMode = $state<FeedMode>('enhanced');
	let showBoxes = $state(true);
	let videoEl = $state<HTMLVideoElement | null>(null);
	let activeStream: MediaStream | null = null;
	let liveCanvas: HTMLCanvasElement | null = null;
	let liveLoopTimer: ReturnType<typeof setTimeout> | null = null;
	let liveAbortController: AbortController | null = null;
	let liveLoopActive = false;

	// Live sensor readings (null until connected over Ethernet to ESP32)
	let depthMeters = $state<number | null>(null);
	let batteryPercent = $state<number | null>(null);
	let rollDeg = $state<number | null>(null);
	let pitchDeg = $state<number | null>(null);
	let yawDeg = $state<number | null>(null);
	let tempCelsius = $state<number | null>(null);

	// Detection history loaded from SQLite via GET /history
	let historyRecords = $state<ApiHistoryRecord[]>([]);
	let historyTotal = $state(0);
	let isLoadingHistory = $state(false);
	let historyError = $state<string | null>(null);
	let selectedHistoryRecord = $state<ApiHistoryRecord | null>(null);
	let historyDialogOpen = $state(false);
	let failedHistoryImages = $state<Record<string, boolean>>({});

	function getHistoryImageUrl(filename: string | null): string | null {
		if (!filename || failedHistoryImages[filename]) return null;
		return `${API_BASE_URL}/results/${encodeURIComponent(filename)}`;
	}

	function markHistoryImageFailed(filename: string | null) {
		if (!filename) return;
		failedHistoryImages = { ...failedHistoryImages, [filename]: true };
	}

	function openHistoryModal(record: ApiHistoryRecord) {
		selectedHistoryRecord = record;
		historyDialogOpen = true;
	}

	// Group all detections that belong to the same stored image upload.
	const selectedHistoryDetections = $derived.by(() => {
		const selected = selectedHistoryRecord;
		if (!selected) return [];
		if (!selected.annotated_image_filename) return [selected];
		return historyRecords.filter(
			(r) => r.annotated_image_filename === selected.annotated_image_filename
		);
	});

	const selectedHistoryImageUrl = $derived.by(() => {
		const filename = selectedHistoryRecord?.annotated_image_filename ?? null;
		if (!filename || failedHistoryImages[filename]) return null;
		return getHistoryImageUrl(filename);
	});

	// Uploaded image YOLOv8 detection state
	let fileInputEl = $state<HTMLInputElement | null>(null);
	let isDetecting = $state(false);
	let annotatedImageUrl = $state<string | null>(null);
	let uploadedFilename = $state<string | null>(null);
	let lastDetectionCount = $state<number | null>(null);
	let detectionError = $state<string | null>(null);
	let detectionMode = $state<'all' | 'items' | 'debris' | 'coco'>('all');
	let confidenceThreshold = $state(0.5);

	function modeLabel(mode: 'all' | 'items' | 'debris' | 'coco'): string {
		if (mode === 'all') return 'All (23)';
		if (mode === 'items') return 'Items (4)';
		if (mode === 'debris') return 'Debris (19)';
		return 'Webcam (COCO)';
	}

	function handleModeChange(nextValue: string) {
		if (!nextValue) return;
		const nextMode = nextValue as 'all' | 'items' | 'debris' | 'coco';
		if (nextMode === detectionMode) return;
		detectionMode = nextMode;

		// Immediately clear stale live frame results so old boxes never show under the new mode.
		if (liveLoopTimer !== null) {
			clearTimeout(liveLoopTimer);
			liveLoopTimer = null;
		}
		if (liveAbortController) {
			liveAbortController.abort();
			liveAbortController = null;
		}
		liveFrameBusy = false;
		liveAnnotatedUrl = null;
		liveDetections = [];
		liveDetectError = null;
		liveUpdatedAt = null;

		if (liveLoopActive && cameraOn && !cameraError) {
			void runLiveDetectionFrame();
		}
	}

	// 6 Thrusters: 2 Forward/Backward, 2 Left/Right, 2 Up/Down
	const thrusterPairs = $derived.by(() => {
		const p = machineRunning ? speedPercent : 0;
		return {
			surge:
				activeCommand === 'FORWARD'
					? `+${p}%`
					: activeCommand === 'BACKWARD'
						? `-${p}%`
						: '0%',
			lateral:
				activeCommand === 'RIGHT' ? `+${p}%` : activeCommand === 'LEFT' ? `-${p}%` : '0%',
			vertical:
				activeCommand === 'UP' ? `+${p}%` : activeCommand === 'DOWN' ? `-${p}%` : '0%'
		};
	});

	$effect(() => {
		if (videoEl && activeStream) {
			videoEl.srcObject = activeStream;
		}
	});

	onMount(() => {
		loadHistory();
	});

	onDestroy(() => {
		stopCameraStream();
	});

	function formatTimestamp(iso: string): string {
		const date = new Date(iso);
		return Number.isNaN(date.getTime()) ? iso : date.toLocaleString();
	}

	async function loadHistory() {
		isLoadingHistory = true;
		historyError = null;

		try {
			const response = await fetch(`${API_BASE_URL}/history?limit=50`);
			if (!response.ok) {
				let message = `Could not load history (HTTP ${response.status}).`;
				try {
					const payload = (await response.json()) as { detail?: string };
					if (payload?.detail) message = payload.detail;
				} catch {
					// Keep fallback HTTP error message.
				}
				throw new Error(message);
			}

			const data = (await response.json()) as ApiHistoryResponse;
			historyRecords = data.records;
			historyTotal = data.total;
		} catch (error) {
			historyError =
				error instanceof TypeError
					? `Cannot reach backend at ${API_BASE_URL}. Start the FastAPI server to load detection history.`
					: error instanceof Error
						? error.message
						: 'Unexpected error while loading detection history.';
		} finally {
			isLoadingHistory = false;
		}
	}

	function stopLiveDetectionLoop() {
		liveLoopActive = false;
		if (liveLoopTimer !== null) {
			clearTimeout(liveLoopTimer);
			liveLoopTimer = null;
		}
		if (liveAbortController) {
			liveAbortController.abort();
			liveAbortController = null;
		}
		liveFrameBusy = false;
		liveAnnotatedUrl = null;
		liveDetections = [];
		liveDetectError = null;
		liveUpdatedAt = null;
	}

	function stopCameraStream() {
		stopLiveDetectionLoop();
		if (activeStream) {
			for (const track of activeStream.getTracks()) track.stop();
			activeStream = null;
		}
		if (videoEl) videoEl.srcObject = null;
	}

	function scheduleNextLiveFrame() {
		if (!liveLoopActive || !cameraOn) return;
		if (liveLoopTimer !== null) clearTimeout(liveLoopTimer);
		liveLoopTimer = setTimeout(() => {
			liveLoopTimer = null;
			void runLiveDetectionFrame();
		}, LIVE_DETECT_INTERVAL_MS);
	}

	async function runLiveDetectionFrame() {
		if (!liveLoopActive || !cameraOn || !activeStream || !videoEl || liveFrameBusy) {
			return;
		}
		if (videoEl.readyState < 2 || !videoEl.videoWidth || !videoEl.videoHeight) {
			scheduleNextLiveFrame();
			return;
		}

		// Scale capture down to max 640px wide for responsive CPU inference.
		const scale = Math.min(1, LIVE_CAPTURE_MAX_WIDTH / videoEl.videoWidth);
		const targetW = Math.max(1, Math.round(videoEl.videoWidth * scale));
		const targetH = Math.max(1, Math.round(videoEl.videoHeight * scale));
		if (!liveCanvas) liveCanvas = document.createElement('canvas');
		liveCanvas.width = targetW;
		liveCanvas.height = targetH;
		const ctx = liveCanvas.getContext('2d');
		if (!ctx) {
			scheduleNextLiveFrame();
			return;
		}
		ctx.drawImage(videoEl, 0, 0, targetW, targetH);

		const blob = await new Promise<Blob | null>((resolve) =>
			liveCanvas?.toBlob(resolve, 'image/jpeg', 0.8)
		);
		if (!blob || !liveLoopActive || !cameraOn) {
			scheduleNextLiveFrame();
			return;
		}

		liveFrameBusy = true;
		const controller = new AbortController();
		liveAbortController = controller;
		const modeForFrame = detectionMode;

		try {
			const formData = new FormData();
			formData.append('file', blob, 'webcam_frame.jpg');

			const response = await fetch(
				`${API_BASE_URL}/detect?mode=${modeForFrame}&conf=${confidenceThreshold.toFixed(2)}&save_history=false`,
				{
					method: 'POST',
					body: formData,
					signal: controller.signal
				}
			);

			if (!response.ok) {
				let message = `Backend error (HTTP ${response.status}).`;
				try {
					const payload = (await response.json()) as { detail?: string };
					if (payload?.detail) message = payload.detail;
				} catch {
					// Keep fallback HTTP error message.
				}
				throw new Error(message);
			}

			const data = (await response.json()) as ApiDetectionResponse;
			if (!liveLoopActive || !cameraOn || modeForFrame !== detectionMode) return;

			liveAnnotatedUrl = `${API_BASE_URL}${data.annotated_image_url}?t=${Date.now()}`;
			liveDetections = data.detections;
			liveUpdatedAt = new Date().toLocaleTimeString();
			liveDetectError = null;
		} catch (error) {
			if (error instanceof DOMException && error.name === 'AbortError') return;
			liveDetectError =
				error instanceof TypeError
					? `Cannot reach backend at ${API_BASE_URL}. Make sure FastAPI is running.`
					: error instanceof Error
						? error.message
						: 'Live detection request failed.';
		} finally {
			if (liveAbortController === controller) liveAbortController = null;
			liveFrameBusy = false;
			scheduleNextLiveFrame();
		}
	}

	function describeCameraError(error: unknown): string {
		if (error && typeof error === 'object' && 'name' in error) {
			const name = String((error as { name: string }).name);
			if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
				return 'Camera permission denied. Allow webcam access in your browser settings and try again.';
			}
			if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
				return 'No webcam found on this device. Connect a camera or use Upload Image instead.';
			}
			if (name === 'NotReadableError' || name === 'TrackStartError') {
				return 'Webcam is already in use by another application. Close it and try again.';
			}
		}
		return 'Could not access webcam. Check browser permissions or use Upload Image instead.';
	}

	async function toggleCamera() {
		if (cameraOn && !cameraError) {
			stopCameraStream();
			cameraOn = false;
			cameraError = null;
			toast('Camera stopped');
			return;
		}

		cameraError = null;
		clearUploadedResult();

		if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
			cameraOn = true;
			cameraError =
				'This browser does not support webcam access (getUserMedia). Try Chrome/Edge on localhost.';
			return;
		}

		try {
			activeStream = await navigator.mediaDevices.getUserMedia({
				video: { width: { ideal: 640 }, height: { ideal: 480 } },
				audio: false
			});
			cameraOn = true;
			if (videoEl) videoEl.srcObject = activeStream;
			liveLoopActive = true;
			scheduleNextLiveFrame();
			toast('Camera started', { description: 'Live YOLOv8 detection is active.' });
		} catch (error) {
			stopCameraStream();
			cameraOn = true;
			cameraError = describeCameraError(error);
		}
	}

	function clearUploadedResult() {
		annotatedImageUrl = null;
		uploadedFilename = null;
		lastDetectionCount = null;
		detectionError = null;
	}

	function openFilePicker() {
		fileInputEl?.click();
	}

	async function handleImageUpload(event: Event) {
		const input = event.currentTarget as HTMLInputElement;
		const file = input.files?.[0];
		// Reset input so selecting the same file again still triggers onchange.
		input.value = '';
		if (!file) return;

		if (cameraOn) {
			stopCameraStream();
			cameraOn = false;
			cameraError = null;
		}

		isDetecting = true;
		detectionError = null;
		annotatedImageUrl = null;
		uploadedFilename = file.name;
		lastDetectionCount = null;

		const formData = new FormData();
		formData.append('file', file);

		try {
			const response = await fetch(
				`${API_BASE_URL}/detect?mode=${detectionMode}&conf=${confidenceThreshold.toFixed(2)}`,
				{
					method: 'POST',
					body: formData
				}
			);

			if (!response.ok) {
				let message = `Detection failed (HTTP ${response.status}).`;
				try {
					const payload = (await response.json()) as { detail?: string };
					if (payload?.detail) message = payload.detail;
				} catch {
					// Keep fallback HTTP error message.
				}
				throw new Error(message);
			}

			const data = (await response.json()) as ApiDetectionResponse;

			annotatedImageUrl = `${API_BASE_URL}${data.annotated_image_url}`;
			uploadedFilename = data.filename;
			lastDetectionCount = data.detection_count;

			// Reload stored history from SQLite so newest records appear immediately.
			await loadHistory();

			toast('Detection complete', {
				description:
					data.detection_count === 0
						? `No objects detected in ${data.filename}.`
						: `${data.detection_count} object${data.detection_count === 1 ? '' : 's'} detected in ${data.filename}.`
			});
		} catch (error) {
			const message =
				error instanceof TypeError
					? `Cannot reach backend at ${API_BASE_URL}. Start the FastAPI server and try again.`
					: error instanceof Error
						? error.message
						: 'Unexpected error during image detection.';
			detectionError = message;
			toast('Detection failed', { description: message });
		} finally {
			isDetecting = false;
		}
	}

	async function captureSnapshot() {
		if (annotatedImageUrl) {
			try {
				const response = await fetch(annotatedImageUrl);
				if (!response.ok) throw new Error('Download failed');
				const blob = await response.blob();
				const objectUrl = URL.createObjectURL(blob);
				const link = document.createElement('a');
				link.download = `aquasentinel-${Date.now()}-result.jpg`;
				link.href = objectUrl;
				link.click();
				URL.revokeObjectURL(objectUrl);
				toast('Annotated image saved');
			} catch {
				window.open(annotatedImageUrl, '_blank', 'noopener,noreferrer');
			}
			return;
		}

		if (!cameraOn || !activeStream || !videoEl) {
			toast('Camera unavailable', {
				description: 'Turn on a connected camera or upload an image first.'
			});
			return;
		}
		const canvas = document.createElement('canvas');
		canvas.width = videoEl.videoWidth || 1280;
		canvas.height = videoEl.videoHeight || 720;
		const ctx = canvas.getContext('2d');
		if (!ctx) return;
		ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
		const link = document.createElement('a');
		link.download = `aquasentinel-${Date.now()}.png`;
		link.href = canvas.toDataURL('image/png');
		link.click();
		toast('Snapshot saved');
	}

	function startMachine() {
		machineRunning = true;
		toast('Machine started', { description: 'All 6 thrusters armed for manual control.' });
	}

	function stopMachine() {
		machineRunning = false;
		activeCommand = 'IDLE';
		lightsOn = false;
		toast('Machine stopped', { description: 'All 6 thrusters set to 0%.' });
	}

	function sendMove(cmd: MoveCommand) {
		if (!machineRunning) {
			toast('Machine is stopped', { description: 'Press Start to enable thruster controls.' });
			return;
		}
		activeCommand = cmd;
	}

	function handleKeydown(event: KeyboardEvent) {
		const target = event.target as HTMLElement | null;
		if (target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)) return;

		if (event.code === 'Space' && machineRunning) {
			event.preventDefault();
			stopMachine();
			return;
		}

		if (!machineRunning) return;

		const key = event.key.toLowerCase();
		if (key === 'w' || key === 'arrowup') sendMove('FORWARD');
		else if (key === 's' || key === 'arrowdown') sendMove('BACKWARD');
		else if (key === 'a' || key === 'arrowleft') sendMove('LEFT');
		else if (key === 'd' || key === 'arrowright') sendMove('RIGHT');
		else if (key === 'q') sendMove('UP');
		else if (key === 'e') sendMove('DOWN');
		else if (key === 'x') sendMove('IDLE');
	}
</script>

<svelte:window onkeydown={handleKeydown} />

<div class="bg-background text-foreground flex min-h-screen flex-col">
	<!-- MINIMAL HEADER -->
	<header class="bg-background/95 sticky top-0 z-20 border-b backdrop-blur">
		<div class="mx-auto flex h-14 w-full max-w-7xl items-center justify-between gap-4 px-4 md:px-6">
			<div class="flex min-w-0 items-center gap-3">
				<div
					class="bg-primary text-primary-foreground flex size-8 shrink-0 items-center justify-center rounded-md"
				>
					<WavesIcon class="size-4" />
				</div>
				<div class="flex min-w-0 items-baseline gap-2">
					<h1 class="truncate text-sm font-semibold tracking-tight md:text-base">AquaSentinel</h1>
					<span class="text-muted-foreground hidden truncate text-xs sm:inline">
						Tethered ROV Control
					</span>
				</div>
			</div>

			<div class="flex shrink-0 items-center gap-2">
				<Badge variant="outline" class="hidden sm:inline-flex">
					<CableIcon data-icon="inline-start" />
					Ethernet: Offline
				</Badge>

				<Badge variant={machineRunning ? 'default' : 'secondary'}>
					{machineRunning ? 'Running' : 'Stopped'}
				</Badge>

				<Button
					variant="ghost"
					size="icon"
					class="relative"
					onclick={toggleMode}
					aria-label="Toggle theme"
				>
					<SunIcon class="scale-100 rotate-0 transition-all dark:scale-0 dark:-rotate-90" />
					<MoonIcon
						class="absolute scale-0 rotate-90 transition-all dark:scale-100 dark:rotate-0"
					/>
					<span class="sr-only">Toggle theme</span>
				</Button>
			</div>
		</div>
	</header>

	<!-- MAIN WORKSPACE -->
	<main class="relative z-0 mx-auto flex w-full max-w-7xl flex-1 flex-col gap-4 p-4 md:p-6">
		<!-- CAMERA FEED + MOVEMENT CONTROLS SIDE BY SIDE -->
		<section class="grid grid-cols-1 gap-4 lg:grid-cols-12">
			<!-- LIVE CAMERA FEED -->
			<Card.Root class="flex flex-col lg:col-span-8">
				<Card.Header>
					<Card.Title>Live Camera</Card.Title>
					<Card.Description>
						Laptop webcam live YOLOv8 detection &amp; image upload
					</Card.Description>
					<Card.Action>
						<div class="flex flex-wrap items-center gap-2">
							<input
								bind:this={fileInputEl}
								type="file"
								accept=".jpg,.jpeg,.png,.bmp,.webp,image/*"
								class="hidden"
								onchange={handleImageUpload}
							/>
							<Button
								variant="outline"
								size="sm"
								onclick={openFilePicker}
								disabled={isDetecting}
							>
								{#if isDetecting}
									<LoaderCircleIcon class="animate-spin" data-icon="inline-start" />
									Analyzing...
								{:else}
									<UploadIcon data-icon="inline-start" />
									Upload Image
								{/if}
							</Button>
							{#if annotatedImageUrl || detectionError}
								<Button variant="ghost" size="sm" onclick={clearUploadedResult} aria-label="Clear uploaded image">
									<XIcon data-icon="inline-start" />
									Clear
								</Button>
							{/if}
							<Button
								variant={cameraOn && !cameraError ? 'default' : 'outline'}
								size="sm"
								onclick={toggleCamera}
							>
								{#if cameraOn && !cameraError}
									<VideoOffIcon data-icon="inline-start" />
									Stop Camera
								{:else}
									<VideoIcon data-icon="inline-start" />
									Start Camera
								{/if}
							</Button>
						</div>
					</Card.Action>
				</Card.Header>

				<Card.Content class="flex flex-1 flex-col gap-3">
					<!-- VIDEO VIEWPORT -->
					<div
						class="bg-muted/40 relative z-0 isolate flex aspect-video max-h-[480px] min-h-72 w-full items-center justify-center overflow-hidden rounded-lg border"
					>
						{#if isDetecting}
							<Empty.Root>
								<Empty.Header>
									<Empty.Media variant="icon">
										<LoaderCircleIcon class="animate-spin" />
									</Empty.Media>
									<Empty.Title>Running YOLOv8 Detection</Empty.Title>
									<Empty.Description>
										Analyzing {uploadedFilename ?? 'uploaded image'} with {modeLabel(detectionMode)} at conf {confidenceThreshold.toFixed(2)}...
									</Empty.Description>
								</Empty.Header>
							</Empty.Root>
						{:else if annotatedImageUrl}
							<img
								src={annotatedImageUrl}
								alt="Annotated YOLOv8 detection result for {uploadedFilename ?? 'uploaded image'}"
								class="absolute inset-0 size-full bg-black/90 object-contain"
							/>
							<div class="absolute top-3 left-3 z-10 flex flex-wrap items-center gap-2">
								<Badge variant="default">YOLOv8 Result</Badge>
								<Badge variant="secondary">
									{lastDetectionCount ?? 0} detected
								</Badge>
								{#if uploadedFilename}
									<Badge variant="outline">{uploadedFilename}</Badge>
								{/if}
							</div>
						{:else if cameraOn && !cameraError}
							<video
								bind:this={videoEl}
								autoplay
								playsinline
								muted
								class="absolute inset-0 size-full bg-black object-contain"
							></video>
							{#if showBoxes && liveAnnotatedUrl}
								<img
									src={liveAnnotatedUrl}
									alt="Live YOLOv8 annotated camera frame"
									class="pointer-events-none absolute inset-0 size-full bg-black object-contain"
								/>
							{/if}
							<div class="absolute top-3 left-3 z-10 flex flex-wrap items-center gap-2">
								<Badge variant="default">LIVE</Badge>
								<Badge variant="secondary">{modeLabel(detectionMode)}</Badge>
								{#if showBoxes}
									<Badge variant="outline">
										{liveFrameBusy ? 'Detecting…' : `${liveDetections.length} detected`}
									</Badge>
								{:else}
									<Badge variant="outline">Boxes Off</Badge>
								{/if}
							</div>
							{#if liveDetectError}
								<div
									class="bg-destructive/90 text-destructive-foreground absolute right-3 bottom-3 left-3 z-10 rounded-md px-3 py-1.5 text-xs"
								>
									{liveDetectError}
								</div>
							{/if}
						{:else}
							<Empty.Root>
								<Empty.Header>
									<Empty.Media variant="icon">
										<VideoOffIcon />
									</Empty.Media>
									<Empty.Title>
										{detectionError
											? 'Detection Error'
											: cameraOn
												? 'Camera Unavailable'
												: 'Camera is Off'}
									</Empty.Title>
									<Empty.Description>
										{detectionError ??
											cameraError ??
											'Click "Start Camera" for live webcam detection or "Upload Image" to analyze a file.'}
									</Empty.Description>
								</Empty.Header>
							</Empty.Root>
						{/if}
					</div>

					{#if cameraOn && !cameraError}
						<div class="bg-muted/40 flex flex-wrap items-center justify-between gap-2 rounded-md border px-3 py-2 text-xs">
							<div class="flex flex-wrap items-center gap-1.5">
								{#if liveDetections.length === 0}
									<span class="text-muted-foreground">
										{liveDetectError
											? 'Waiting for backend response…'
											: liveUpdatedAt
												? 'No objects detected in latest frame.'
												: 'Waiting for first detection frame…'}
									</span>
								{:else}
									{#each liveDetections as det, i (`${det.class_id}-${i}`)}
										<Badge variant="secondary" class="font-mono">
											{det.class_name} {(det.confidence * 100).toFixed(1)}%
										</Badge>
									{/each}
								{/if}
							</div>
							{#if liveUpdatedAt}
								<span class="text-muted-foreground font-mono text-[11px]">
									Updated {liveUpdatedAt}
								</span>
							{/if}
						</div>
					{/if}
					{#if detectionMode === 'coco'}
						<p
							class="bg-muted/50 text-muted-foreground rounded-md border px-3 py-1.5 text-[11px]"
						>
							<strong>Webcam (COCO):</strong> General-purpose pretrained YOLOv8n + OpenCV YuNet face
							detector (full body, upper body, close-up face-only → <code>person</code>; plus bottle,
							cell phone, etc.) — not an AquaSentinel underwater-trained model.
						</p>
					{/if}
				</Card.Content>

				<Card.Footer class="flex flex-col gap-3 border-t">
					<div class="flex w-full flex-wrap items-center justify-between gap-3">
						<div class="flex flex-wrap items-center gap-2">
							<ToggleGroup.Root type="single" variant="outline" size="sm" bind:value={feedMode}>
								<ToggleGroup.Item value="raw">Raw</ToggleGroup.Item>
								<ToggleGroup.Item value="enhanced">Enhanced</ToggleGroup.Item>
							</ToggleGroup.Root>
							<ToggleGroup.Root
								type="single"
								variant="outline"
								size="sm"
								value={detectionMode}
								onValueChange={handleModeChange}
							>
								<ToggleGroup.Item value="all">All (23)</ToggleGroup.Item>
								<ToggleGroup.Item value="items">Items (4)</ToggleGroup.Item>
								<ToggleGroup.Item value="debris">Debris (19)</ToggleGroup.Item>
								<ToggleGroup.Item value="coco">Webcam (COCO)</ToggleGroup.Item>
							</ToggleGroup.Root>
						</div>

						<div class="flex flex-wrap items-center gap-4">
							<label class="flex items-center gap-2 text-xs font-medium">
								<Switch size="sm" bind:checked={showBoxes} />
								YOLO Boxes
							</label>
							<Button variant="outline" size="sm" onclick={captureSnapshot}>
								<CameraIcon data-icon="inline-start" />
								Snapshot
							</Button>
						</div>
					</div>

					<div class="flex w-full flex-wrap items-center gap-3">
						<span class="text-xs font-medium whitespace-nowrap">
							Confidence: <span class="font-mono">{confidenceThreshold.toFixed(2)}</span>
						</span>
						<div class="min-w-36 flex-1 max-w-xs">
							<Slider
								type="single"
								bind:value={confidenceThreshold}
								min={0.1}
								max={0.95}
								step={0.05}
							/>
						</div>
						<span class="text-muted-foreground text-[11px]">
							Default 0.50 (lower to catch fainter objects, raise to reduce false positives)
						</span>
					</div>
				</Card.Footer>
			</Card.Root>

			<!-- MACHINE & 6-THRUSTER MOVEMENT CONTROLS -->
			<Card.Root class="flex flex-col lg:col-span-4">
				<Card.Header>
					<Card.Title>Controls</Card.Title>
					<Card.Description>6 thrusters · Manual operation</Card.Description>
					<Card.Action>
						<Badge variant="outline">{activeCommand}</Badge>
					</Card.Action>
				</Card.Header>

				<Card.Content class="flex flex-1 flex-col gap-5">
					<!-- START / STOP MACHINE -->
					<div class="grid grid-cols-2 gap-2">
						<Button size="lg" onclick={startMachine} disabled={machineRunning}>
							<PlayIcon data-icon="inline-start" />
							Start
						</Button>
						<Button
							variant="outline"
							size="lg"
							onclick={stopMachine}
							disabled={!machineRunning}
						>
							<SquareIcon data-icon="inline-start" />
							Stop
						</Button>
					</div>

					<Separator />

					<!-- DIRECTIONAL PAD: FWD/BACK + LEFT/RIGHT + UP/DOWN -->
					<div class="flex flex-col gap-3">
						<div class="grid grid-cols-3 gap-2">
							<Button
								variant={activeCommand === 'UP' ? 'default' : 'outline'}
								size="lg"
								onclick={() => sendMove('UP')}
								disabled={!machineRunning}
							>
								<ChevronUpIcon data-icon="inline-start" />
								Up
							</Button>
							<Button
								variant={activeCommand === 'FORWARD' ? 'default' : 'secondary'}
								size="lg"
								onclick={() => sendMove('FORWARD')}
								disabled={!machineRunning}
							>
								<ArrowUpIcon data-icon="inline-start" />
								Fwd
							</Button>
							<Button
								variant={activeCommand === 'DOWN' ? 'default' : 'outline'}
								size="lg"
								onclick={() => sendMove('DOWN')}
								disabled={!machineRunning}
							>
								<ChevronDownIcon data-icon="inline-start" />
								Down
							</Button>

							<Button
								variant={activeCommand === 'LEFT' ? 'default' : 'secondary'}
								size="lg"
								onclick={() => sendMove('LEFT')}
								disabled={!machineRunning}
							>
								<ArrowLeftIcon data-icon="inline-start" />
								Left
							</Button>
							<Button
								variant="outline"
								size="lg"
								onclick={() => sendMove('IDLE')}
								disabled={!machineRunning}
							>
								Hold
							</Button>
							<Button
								variant={activeCommand === 'RIGHT' ? 'default' : 'secondary'}
								size="lg"
								onclick={() => sendMove('RIGHT')}
								disabled={!machineRunning}
							>
								<ArrowRightIcon data-icon="inline-start" />
								Right
							</Button>

							<div></div>
							<Button
								variant={activeCommand === 'BACKWARD' ? 'default' : 'secondary'}
								size="lg"
								onclick={() => sendMove('BACKWARD')}
								disabled={!machineRunning}
							>
								<ArrowDownIcon data-icon="inline-start" />
								Back
							</Button>
							<div></div>
						</div>

						<!-- 6-THRUSTER PAIR READOUT -->
						<div class="grid grid-cols-3 gap-2 text-center">
							<div class="bg-muted/50 rounded-md border px-2 py-2">
								<p class="text-muted-foreground text-[11px]">Fwd/Back ×2</p>
								<p class="font-mono text-xs font-semibold">{thrusterPairs.surge}</p>
							</div>
							<div class="bg-muted/50 rounded-md border px-2 py-2">
								<p class="text-muted-foreground text-[11px]">Left/Right ×2</p>
								<p class="font-mono text-xs font-semibold">{thrusterPairs.lateral}</p>
							</div>
							<div class="bg-muted/50 rounded-md border px-2 py-2">
								<p class="text-muted-foreground text-[11px]">Up/Down ×2</p>
								<p class="font-mono text-xs font-semibold">{thrusterPairs.vertical}</p>
							</div>
						</div>
					</div>

					<Separator />

					<!-- SPEED & LIGHTS -->
					<div class="flex flex-col gap-4">
						<div class="flex flex-col gap-2">
							<div class="flex items-center justify-between text-xs">
								<span class="font-medium">Speed</span>
								<span class="text-muted-foreground font-mono">{speedPercent}%</span>
							</div>
							<Slider type="single" bind:value={speedPercent} min={10} max={100} step={5} />
						</div>

						<div class="flex items-center justify-between">
							<span class="flex items-center gap-2 text-xs font-medium">
								<LightbulbIcon class="size-4" />
								LED Lights
							</span>
							<Switch bind:checked={lightsOn} />
						</div>
					</div>
				</Card.Content>

				<Card.Footer class="flex flex-col gap-2 border-t">
					<Button
						variant="outline"
						class="w-full"
						onclick={stopMachine}
						disabled={!machineRunning}
					>
						<OctagonAlertIcon data-icon="inline-start" />
						Emergency Stop (Space)
					</Button>
					<p class="text-muted-foreground text-center text-[11px]">
						WASD move · Q/E up/down · X hold
					</p>
				</Card.Footer>
			</Card.Root>
		</section>

		<!-- COMPACT SENSOR & BATTERY READINGS -->
		<section class="grid grid-cols-2 gap-4 lg:grid-cols-4">
			<Card.Root size="sm">
				<Card.Header>
					<Card.Description>Depth</Card.Description>
					<Card.Action>
						<GaugeIcon class="text-muted-foreground size-4" />
					</Card.Action>
				</Card.Header>
				<Card.Content>
					<p class="font-mono text-2xl font-semibold tracking-tight">
						{depthMeters !== null ? `${depthMeters.toFixed(1)} m` : '-- m'}
					</p>
					<p class="text-muted-foreground mt-1 text-xs">Pressure sensor</p>
				</Card.Content>
			</Card.Root>

			<Card.Root size="sm">
				<Card.Header>
					<Card.Description>Battery</Card.Description>
					<Card.Action>
						<BatteryIcon class="text-muted-foreground size-4" />
					</Card.Action>
				</Card.Header>
				<Card.Content class="flex flex-col gap-2">
					<p class="font-mono text-2xl font-semibold tracking-tight">
						{batteryPercent !== null ? `${batteryPercent}%` : '-- %'}
					</p>
					<Progress value={batteryPercent ?? 0} />
				</Card.Content>
			</Card.Root>

			<Card.Root size="sm">
				<Card.Header>
					<Card.Description>Orientation (IMU)</Card.Description>
					<Card.Action>
						<CompassIcon class="text-muted-foreground size-4" />
					</Card.Action>
				</Card.Header>
				<Card.Content>
					<p class="font-mono text-sm font-semibold">
						R {rollDeg !== null ? `${rollDeg}°` : '--'} · P {pitchDeg !== null ? `${pitchDeg}°` : '--'} · Y {yawDeg !== null ? `${yawDeg}°` : '--'}
					</p>
					<p class="text-muted-foreground mt-2 text-xs">Roll · Pitch · Yaw</p>
				</Card.Content>
			</Card.Root>

			<Card.Root size="sm">
				<Card.Header>
					<Card.Description>Temperature</Card.Description>
					<Card.Action>
						<ThermometerIcon class="text-muted-foreground size-4" />
					</Card.Action>
				</Card.Header>
				<Card.Content>
					<p class="font-mono text-2xl font-semibold tracking-tight">
						{tempCelsius !== null ? `${tempCelsius.toFixed(1)} °C` : '-- °C'}
					</p>
					<p class="text-muted-foreground mt-1 text-xs">Water sensor</p>
				</Card.Content>
			</Card.Root>
		</section>

		<!-- DETECTIONS / HISTORY -->
		<Card.Root>
			<Card.Header>
				<Card.Title>Detection History</Card.Title>
				<Card.Description>
					Stored YOLOv8 detections from SQLite (newest first)
				</Card.Description>
				<Card.Action>
					<div class="flex items-center gap-2">
						<Badge variant="outline">
							<ScanEyeIcon data-icon="inline-start" />
							{historyTotal} stored
						</Badge>
						<Button
							variant="outline"
							size="sm"
							onclick={loadHistory}
							disabled={isLoadingHistory}
						>
							<RefreshCwIcon
								class={isLoadingHistory ? 'animate-spin' : ''}
								data-icon="inline-start"
							/>
							Refresh
						</Button>
					</div>
				</Card.Action>
			</Card.Header>
			<Card.Content>
				{#if isLoadingHistory && historyRecords.length === 0}
					<Empty.Root class="border">
						<Empty.Header>
							<Empty.Media variant="icon">
								<LoaderCircleIcon class="animate-spin" />
							</Empty.Media>
							<Empty.Title>Loading detection history</Empty.Title>
							<Empty.Description>
								Fetching stored records from {API_BASE_URL}/history...
							</Empty.Description>
						</Empty.Header>
					</Empty.Root>
				{:else if historyError}
					<Empty.Root class="border">
						<Empty.Header>
							<Empty.Media variant="icon">
								<ScanEyeIcon />
							</Empty.Media>
							<Empty.Title>Could not load detection history</Empty.Title>
							<Empty.Description>{historyError}</Empty.Description>
							<Button variant="outline" size="sm" class="mt-2" onclick={loadHistory}>
								<RefreshCwIcon data-icon="inline-start" />
								Retry
							</Button>
						</Empty.Header>
					</Empty.Root>
				{:else if historyRecords.length === 0}
					<Empty.Root class="border">
						<Empty.Header>
							<Empty.Media variant="icon">
								<ScanEyeIcon />
							</Empty.Media>
							<Empty.Title>No detection history yet</Empty.Title>
							<Empty.Description>
								Detected objects from uploaded images will be saved to SQLite and appear here.
							</Empty.Description>
						</Empty.Header>
					</Empty.Root>
				{:else}
					<div class="overflow-x-auto">
						<Table.Root>
							<Table.Header>
								<Table.Row>
									<Table.Head class="w-20">Image</Table.Head>
									<Table.Head>Time</Table.Head>
									<Table.Head>Object</Table.Head>
									<Table.Head>Confidence</Table.Head>
									<Table.Head class="text-right">Filename</Table.Head>
								</Table.Row>
							</Table.Header>
							<Table.Body>
								{#each historyRecords as row (row.id)}
									<Table.Row
										class="hover:bg-muted/60 cursor-pointer transition-colors"
										onclick={() => openHistoryModal(row)}
										onkeydown={(e) => {
											if (e.key === 'Enter' || e.key === ' ') {
												e.preventDefault();
												openHistoryModal(row);
											}
										}}
										tabindex={0}
										role="button"
										aria-label="Inspect detection for {row.object_name} in {row.image_filename}"
									>
										<Table.Cell class="py-2">
											{#if getHistoryImageUrl(row.annotated_image_filename)}
												<img
													src={getHistoryImageUrl(row.annotated_image_filename)}
													alt="Detection thumbnail for {row.image_filename}"
													loading="lazy"
													class="bg-muted h-10 w-14 shrink-0 rounded border object-cover"
													onerror={() => markHistoryImageFailed(row.annotated_image_filename)}
												/>
											{:else}
												<div
													class="bg-muted text-muted-foreground flex h-10 w-14 shrink-0 items-center justify-center rounded border"
													title="Stored image unavailable"
												>
													<ImageOffIcon class="size-4" />
												</div>
											{/if}
										</Table.Cell>
										<Table.Cell class="text-muted-foreground font-mono text-xs whitespace-nowrap">
											{formatTimestamp(row.timestamp)}
										</Table.Cell>
										<Table.Cell class="font-medium whitespace-nowrap">{row.object_name}</Table.Cell>
										<Table.Cell class="font-mono text-xs whitespace-nowrap">
											{(row.confidence * 100).toFixed(1)}%
										</Table.Cell>
										<Table.Cell class="max-w-[240px] truncate text-right font-mono text-xs">
											{row.image_filename}
										</Table.Cell>
									</Table.Row>
								{/each}
							</Table.Body>
						</Table.Root>
					</div>
				{/if}
			</Card.Content>
		</Card.Root>
	</main>

	<!-- DETECTION HISTORY IMAGE POPUP / MODAL -->
	<Dialog.Root bind:open={historyDialogOpen}>
		<Dialog.Content class="max-h-[90vh] overflow-y-auto sm:max-w-3xl">
			{#if selectedHistoryRecord}
				<Dialog.Header>
					<Dialog.Title>Detection Details</Dialog.Title>
					<Dialog.Description>
						Stored annotated result image and detection metadata
					</Dialog.Description>
				</Dialog.Header>

				<div class="grid grid-cols-1 gap-4 md:grid-cols-5">
					<div class="md:col-span-3">
						<div
							class="bg-muted/40 flex min-h-48 items-center justify-center overflow-hidden rounded-lg border"
						>
							{#if selectedHistoryImageUrl}
								<img
									src={selectedHistoryImageUrl}
									alt="Full annotated detection image for {selectedHistoryRecord.image_filename}"
									class="max-h-[60vh] w-full bg-black/90 object-contain"
									onerror={() =>
										markHistoryImageFailed(selectedHistoryRecord?.annotated_image_filename ?? null)}
								/>
							{:else}
								<div class="text-muted-foreground flex flex-col items-center gap-2 p-8 text-xs">
									<ImageOffIcon class="size-6" />
									<span>Stored image unavailable</span>
								</div>
							{/if}
						</div>
					</div>

					<div class="flex flex-col gap-4 md:col-span-2">
						<div class="flex flex-col gap-2">
							<p class="text-muted-foreground text-xs font-medium uppercase tracking-wide">
								Detected Objects ({selectedHistoryDetections.length})
							</p>
							<div class="flex flex-col gap-2">
								{#each selectedHistoryDetections as det (det.id)}
									<div
										class="flex items-center justify-between gap-2 rounded-md border px-3 py-2 text-xs"
									>
										<span class="font-medium">{det.object_name}</span>
										<Badge variant="secondary" class="font-mono">
											{(det.confidence * 100).toFixed(1)}%
										</Badge>
									</div>
								{/each}
							</div>
						</div>

						<Separator />

						<div class="flex flex-col gap-3 text-xs">
							<div>
								<p class="text-muted-foreground font-medium">Upload Filename</p>
								<p class="mt-0.5 font-mono break-all">
									{selectedHistoryRecord.image_filename}
								</p>
							</div>
							<div>
								<p class="text-muted-foreground font-medium">Detection Timestamp</p>
								<p class="mt-0.5 font-mono">
									{formatTimestamp(selectedHistoryRecord.timestamp)}
								</p>
							</div>
							<p class="text-muted-foreground text-[11px] leading-relaxed">
								Showing the stored annotated result image (the backend does not save separate
								unannotated originals).
							</p>
						</div>
					</div>
				</div>

				<Dialog.Footer>
					<Dialog.Close>
						{#snippet child({ props })}
							<Button variant="outline" size="sm" {...props}>Close</Button>
						{/snippet}
					</Dialog.Close>
				</Dialog.Footer>
			{/if}
		</Dialog.Content>
	</Dialog.Root>
</div>
