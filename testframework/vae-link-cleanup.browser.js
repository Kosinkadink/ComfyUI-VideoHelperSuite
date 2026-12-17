// Run in a loaded ComfyUI browser console with VideoHelperSuite installed.
// Each case uses its own graph and never queues a workflow.
(async () => {
    const waitForCleanup = () => new Promise(resolve => setTimeout(resolve, 100))
    const results = []
    for (const type of ['VHS_VideoCombine', 'VHS_LoadVideo']) {
        for (const action of ['remove', 'keep', 'reconnect', 'remove and re-add', 'rapid remove', 'rapid keep', 'remove with VAE']) {
            const graph = new LGraph()
            const addNode = name => {
                const node = LiteGraph.createNode(name)
                graph.add(node)
                return node
            }
            const node = addNode(type)
            const vae = addNode('VAELoader')
            const vaeSlot = node.inputs.findIndex(input => input.type === 'VAE')
            const combine = type === 'VHS_VideoCombine'
            if (!vae.connect(0, node, vaeSlot)) throw Error('Could not connect VAE')
            if (!action.startsWith('rapid')) await waitForCleanup()

            const peer = addNode(combine ? 'EmptyLatentImage' : 'VAEDecode')
            const link = combine ? peer.connect(0, node, 0) : node.connect(0, peer, 0)
            if (!link) throw Error('Could not connect latent data')
            if (action !== 'remove with VAE') node.disconnectInput(vaeSlot)
            if (action === 'reconnect') vae.connect(0, node, vaeSlot)
            if (action.includes('remove')) graph.remove(node)
            let linkedInput = (combine ? node : peer).inputs[0]
            if (action === 'remove and re-add') {
                graph.add(node)
                const replacement = addNode(combine ? 'EmptyImage' : 'PreviewImage')
                const newLink = combine ? replacement.connect(0, node, 0) : node.connect(0, replacement, 0)
                if (!newLink) throw Error('Could not connect replacement image')
                linkedInput = (combine ? node : replacement).inputs[0]
            }

            // Count only asynchronous cleanup, after LiteGraph's synchronous removal.
            const disconnect = combine ? 'disconnectInput' : 'disconnectOutput'
            const original = node[disconnect]
            let calls = 0
            const errors = []
            const recordError = event => errors.push(event.message)
            window.addEventListener('error', recordError)
            try {
                node[disconnect] = function (...args) {
                    calls++
                    return original.apply(this, args)
                }
                await waitForCleanup()
            } finally {
                node[disconnect] = original
                window.removeEventListener('error', recordError)
            }
            const linked = linkedInput.link != null
            const pass = !errors.length && calls === (action.endsWith('keep') ? 1 : 0)
                && linked === (action === 'reconnect' || action === 'remove and re-add')
            results.push({type, action, calls, linked, errors, pass})
        }
    }
    console.table(results)
    const failures = results.filter(result => !result.pass)
    if (failures.length) {
        throw Error(failures.map(result => result.type + ': ' + result.action).join(', '))
    }
    return results
})()
