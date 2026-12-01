<script lang="ts">
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import ModelsSelectorList from '#lib/components/app/models/ModelsSelector/ModelsSelectorList.svelte';
	import type { GroupedModelOptions, ModelItem } from '#lib/utils/index.ts';

	interface Props {
		currentModel: string | null;
<<<<<<< HEAD
=======
		favorites?: ModelItem[];
>>>>>>> upstream/master
		groups: GroupedModelOptions;
		loaded?: ModelItem[];
	}

<<<<<<< HEAD
	let { currentModel, groups, loaded = [] }: Props = $props();
=======
	let { currentModel, favorites = [], groups, loaded = [] }: Props = $props();
>>>>>>> upstream/master
</script>

<!-- The rows mount tooltips, which need the provider +layout.svelte supplies. -->
<Tooltip.Provider>
<<<<<<< HEAD
	<ModelsSelectorList activeId={null} {currentModel} {groups} {loaded} onSelect={() => {}} />
=======
	<ModelsSelectorList
		activeId={null}
		{currentModel}
		{favorites}
		{groups}
		{loaded}
		onSelect={() => {}}
	/>
>>>>>>> upstream/master
</Tooltip.Provider>
