/* Preserve compact Enter-to-search while allowing the shared query to
 * contain literal newlines entered in the expanded textarea. */
document.addEventListener("keydown", (event) => {
    if (event.target?.id !== "semantic-query" || event.key !== "Enter" ||
        event.isComposing || event.keyCode === 229) {
        return;
    }
    event.preventDefault();
    if (!event.repeat) {
        document.getElementById("semantic-search-button")?.click();
    }
});
