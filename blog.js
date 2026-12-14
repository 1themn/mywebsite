
// All available blogs
const blogs = {
    "makemore": "blogs/language-model-from-scratch/lm-from-scratch.md"
};

const params = new URLSearchParams(window.location.search);
const blogName = params.get("post") || "makemore";

const filePath = blogs[blogName];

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
        content.innerHTML = DOMPurify.sanitize(
            marked.parse(markdown)
        );

        // Fix relative image paths
        content.querySelectorAll("img").forEach(img => {
            const base = new URL(filePath, window.location.href);
            img.src = new URL(img.getAttribute("src"), base).href;
        });

        // Highlight code blocks
        content.querySelectorAll("pre code").forEach(block => {
            hljs.highlightElement(block);
        });

        // Render mathematical equations
        await MathJax.typesetPromise([content]);

    } catch (error) {
        content.textContent = error.message;
    }
}

loadBlog();
