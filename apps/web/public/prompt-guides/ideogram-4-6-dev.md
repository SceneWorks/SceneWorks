# Ideogram 4.6 Dev

Describe the image you want, including any text that should appear. Local Magic Prompt expands your description before generation. Choose **Raw plain text** to send your words directly, or **Structured JSON caption** to submit your own Ideogram 4.6 caption.

For a structured text-to-image prompt, describe the scene in a JSON caption. For a structured edit, use an `instruction_caption` object as shown in the official guide.

For an edit, put the image you want to change first. Add any supporting images in the order you refer to them. You can repeat an image in several slots. For example, “Keep the pose from image 1 and give the jacket the red stitching shown in image 2.”

**Use the first reference’s original dimensions** restores the first image’s exact size after generation. To request a different canvas, turn this off and choose its dimensions. **Snapback** restores unchanged pixels when the output has the same dimensions as the first image.

**Normalized Attention Guidance (NAG)** in **Sampling** is this model's negative prompt: it steers away from what you list in **NAG negative prompt**, such as `misspelled words, watermark`, inside the model's attention. The model already runs with classifier-free guidance off. **Phi** sets the strength (initial **4.0**), **Alpha** blends the guided result with the unguided one (initial **0.25**) and **Tau** caps how far a step can be pushed (initial **2.5**); Phi or Alpha at **0** turns NAG off.

[Official prompting guide](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/docs/prompting.md)
