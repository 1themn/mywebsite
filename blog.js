
// All available blogs
const blogs = {
    "autograd": "blogs/autograd_from_scratch/autograd-from-scratch.md",
    "bm": "blogs/language-model-from-scratch/bigram-language-model-from-scratch/lm-from-scratch.md",
    "mlp": "blogs/language-model-from-scratch/mlp-language-model-from-scratch/mlp-language-model-from-scratch.md"
};

const params = new URLSearchParams(window.location.search);
const post = params.get("post") || "bm";
const filePath = blogs[post];

const backLink = document.querySelector(".blog-container > a");
if (backLink && (post === "bm" || post === "mlp")) {
    backLink.href = "language-model.html";
    backLink.textContent = "← All parts of Language Model from Scratch";
}

// Keep TeX escapes and aligned row breaks intact until MathJax reads them.
const displayMath = {
    name: "displayMath",
    level: "block",
    tokenizer(source) {
        const match = /^\$\$[ \t]*\r?\n[\s\S]*?\n\$\$[ \t]*(?:\r?\n|$)/.exec(source);
        if (match) return { type: "displayMath", raw: match[0] };
    },
    renderer({ raw }) {
        const block = document.createElement("div");
        block.textContent = raw;
        return block.outerHTML;
    }
};

async function loadBlog() {
    const content = document.getElementById("blog-content");

    try {
        if (!filePath) {
            throw new Error("Blog not found");
        }

        const response = await fetch(filePath);

        if (!response.ok) {
            throw new Error("Could not load blog");
        }

        const markdown = await response.text();

        // Convert Markdown into HTML
        content.textContent = markdown;
        const parser = new marked.Marked({ extensions: [displayMath] });
        content.innerHTML = DOMPurify.sanitize(parser.parse(markdown));

        // Fix relative image paths
        content.querySelectorAll("img").forEach(img => {
            const base = new URL(filePath, window.location.href);
            img.src = new URL(img.getAttribute("src"), base).href;
        });

    } catch (error) {
        if (!content.textContent.trim() || content.textContent.trim() === "Loading...") {
            content.textContent = error.message;
        }
        console.error(error);
        return;
    }

    // Optional enhancements must never replace the article with an error.
    try {
        await MathJax.startup.promise;
        await MathJax.typesetPromise([content]);
    } catch (error) {
        console.error("Math rendering failed", error);
    }
    content.querySelectorAll("pre code").forEach(block => {
        window.hljs?.highlightElement(block);
    });
}

loadBlog();
