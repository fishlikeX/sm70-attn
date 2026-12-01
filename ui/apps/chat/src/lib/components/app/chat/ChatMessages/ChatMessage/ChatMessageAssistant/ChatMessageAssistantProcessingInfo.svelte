<script lang="ts">
<<<<<<< HEAD
	import type { UseProcessingStateReturn } from '#lib/hooks/use-processing-state.svelte.ts';
	import { fade } from 'svelte/transition';

	interface Props {
		modelLoadingText: string | null;
		processingState: UseProcessingStateReturn;
		position: 'top' | 'bottom';
	}

	let { modelLoadingText, position, processingState }: Props = $props();

	const marginClass = $derived(position === 'top' ? 'mt-6' : 'mt-4');
</script>

<div in:fade class="{marginClass} w-full max-w-3xl">
	<div class="flex flex-col items-start gap-2">
		<span class="shimmer-text text-body-sm">
			{modelLoadingText ??
				processingState.getPromptProgressText() ??
				processingState.getProcessingMessage() ??
				'Processing...'}
		</span>
	</div>
=======
	// One status row for a reply that is waiting on the server: loading the
	// model, processing the prompt. It has the same box as a trace row, so
	// the row that comes next takes its place without moving what is below.

	interface Props {
		text: string;
	}

	let { text }: Props = $props();
</script>

<div class="py-1.5 text-body-sm">
	<span class="shimmer-text font-medium">{text}</span>
>>>>>>> upstream/master
</div>
