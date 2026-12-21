<script lang="ts">
	import { onDestroy } from 'svelte';
	import * as Card from '#lib/components/ui/card/index.js';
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
	import LightbulbIcon from '@lucide/svelte/icons/lightbulb';
	import MoonIcon from '@lucide/svelte/icons/moon';
	import OctagonAlertIcon from '@lucide/svelte/icons/octagon-alert';
	import PlayIcon from '@lucide/svelte/icons/play';
	import ScanEyeIcon from '@lucide/svelte/icons/scan-eye';
	import SquareIcon from '@lucide/svelte/icons/square';
	import SunIcon from '@lucide/svelte/icons/sun';
	import ThermometerIcon from '@lucide/svelte/icons/thermometer';
	import VideoIcon from '@lucide/svelte/icons/video';
	import VideoOffIcon from '@lucide/svelte/icons/video-off';
	import WavesIcon from '@lucide/svelte/icons/waves';

	type MoveCommand = 'IDLE' | 'FORWARD' | 'BACKWARD' | 'LEFT' | 'RIGHT' | 'UP' | 'DOWN';
	type FeedMode = 'raw' | 'enhanced';

	type DetectionRow = {
		id: number;
		time: string;
		label: string;
		confidence: string;
		depth: string;
	};

	// Machine state
	let machineRunning = $state(false);
	let activeCommand = $state<MoveCommand>('IDLE');
	let speedPercent = $state(50);
	let lightsOn = $state(false);

	// Camera & live feedback state
	let cameraOn = $state(false);
	let cameraError = $state<string | null>(null);
	let feedMode = $state<FeedMode>('enhanced');
	let showBoxes = $state(true);
	let videoEl = $state<HTMLVideoElement | null>(null);
	let activeStream: MediaStream | null = null;

	// Live sensor readings (null until connected over Ethernet to ESP32)
	let depthMeters = $state<number | null>(null);
	let batteryPercent = $state<number | null>(null);
	let rollDeg = $state<number | null>(null);
	let pitchDeg = $state<number | null>(null);
	let yawDeg = $state<number | null>(null);
	let tempCelsius = $state<number | null>(null);

	// Detections (empty until PC-side YOLO stream produces results)
	let detections = $state<DetectionRow[]>([]);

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

	onDestroy(() => {
		stopCameraStream();
	});

	function stopCameraStream() {
		if (activeStream) {
			for (const track of activeStream.getTracks()) track.stop();
			activeStream = null;
		}
		if (videoEl) videoEl.srcObject = null;
	}

	async function toggleCamera() {
		if (cameraOn) {
			stopCameraStream();
			cameraOn = false;
			cameraError = null;
			toast('Camera turned off');
			return;
		}

		cameraError = null;
		cameraOn = true;

		if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
			cameraError = 'Waiting for Ethernet camera stream from robot.';
			return;
		}

		try {
			activeStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
			if (videoEl) videoEl.srcObject = activeStream;
			toast('Camera turned on', { description: 'Showing live local video feedback.' });
		} catch {
			stopCameraStream();
			cameraError = 'No local camera detected. Waiting for Ethernet stream from robot.';
		}
	}

	function captureSnapshot() {
		if (!cameraOn || !activeStream || !videoEl) {
			toast('Camera unavailable', { description: 'Turn on a connected camera to capture.' });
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
					<Card.Title>Live Camera Feed</Card.Title>
					<Card.Description>
						Ethernet video processed on this PC (OpenCV &amp; YOLO)
					</Card.Description>
					<Card.Action>
						<div class="flex items-center gap-2">
							<Button
								variant={cameraOn ? 'default' : 'outline'}
								size="sm"
								onclick={toggleCamera}
							>
								{#if cameraOn}
									<VideoIcon data-icon="inline-start" />
									Camera On
								{:else}
									<VideoOffIcon data-icon="inline-start" />
									Turn On Camera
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
						{#if cameraOn && !cameraError}
							<video
								bind:this={videoEl}
								autoplay
								playsinline
								muted
								class="absolute inset-0 size-full object-cover"
							></video>
							<div class="absolute top-3 left-3 z-10 flex items-center gap-2">
								<Badge variant="default">LIVE</Badge>
								<Badge variant="secondary">
									{feedMode === 'enhanced' ? 'OpenCV Enhanced' : 'Raw'}
								</Badge>
								{#if showBoxes}
									<Badge variant="outline">YOLO Boxes On</Badge>
								{/if}
							</div>
						{:else}
							<Empty.Root>
								<Empty.Header>
									<Empty.Media variant="icon">
										<VideoOffIcon />
									</Empty.Media>
									<Empty.Title>
										{cameraOn ? 'No Camera Signal' : 'Camera is Off'}
									</Empty.Title>
									<Empty.Description>
										{cameraError ??
											'Click "Turn On Camera" to view live feedback from the underwater camera.'}
									</Empty.Description>
								</Empty.Header>
							</Empty.Root>
						{/if}
					</div>
				</Card.Content>

				<Card.Footer class="flex flex-wrap items-center justify-between gap-3 border-t">
					<ToggleGroup.Root type="single" variant="outline" size="sm" bind:value={feedMode}>
						<ToggleGroup.Item value="raw">Raw</ToggleGroup.Item>
						<ToggleGroup.Item value="enhanced">Enhanced</ToggleGroup.Item>
					</ToggleGroup.Root>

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

		<!-- DETECTIONS -->
		<Card.Root>
			<Card.Header>
				<Card.Title>Detections</Card.Title>
				<Card.Description>Latest objects detected by YOLOv8 on this PC</Card.Description>
				<Card.Action>
					<Badge variant="outline">
						<ScanEyeIcon data-icon="inline-start" />
						{detections.length} logged
					</Badge>
				</Card.Action>
			</Card.Header>
			<Card.Content>
				{#if detections.length === 0}
					<Empty.Root class="border">
						<Empty.Header>
							<Empty.Media variant="icon">
								<ScanEyeIcon />
							</Empty.Media>
							<Empty.Title>No detections yet</Empty.Title>
							<Empty.Description>
								Detected objects, confidence scores, and depth will appear here when the live feed is active.
							</Empty.Description>
						</Empty.Header>
					</Empty.Root>
				{:else}
					<Table.Root>
						<Table.Header>
							<Table.Row>
								<Table.Head>Time</Table.Head>
								<Table.Head>Object</Table.Head>
								<Table.Head>Confidence</Table.Head>
								<Table.Head class="text-right">Depth</Table.Head>
							</Table.Row>
						</Table.Header>
						<Table.Body>
							{#each detections as row (row.id)}
								<Table.Row>
									<Table.Cell class="text-muted-foreground font-mono text-xs">{row.time}</Table.Cell>
									<Table.Cell class="font-medium">{row.label}</Table.Cell>
									<Table.Cell class="font-mono text-xs">{row.confidence}</Table.Cell>
									<Table.Cell class="text-right font-mono text-xs">{row.depth}</Table.Cell>
								</Table.Row>
							{/each}
						</Table.Body>
					</Table.Root>
				{/if}
			</Card.Content>
		</Card.Root>
	</main>
</div>
