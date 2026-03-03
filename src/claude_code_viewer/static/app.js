const toolDetails = Array.from(document.querySelectorAll(".tool-block"));
const actionButtons = Array.from(document.querySelectorAll("[data-action]"));

function setToolDetails(expanded) {
  for (const details of toolDetails) {
    details.open = expanded;
  }
}

for (const button of actionButtons) {
  button.addEventListener("click", () => {
    const action = button.dataset.action;
    if (action === "expand-tools") {
      setToolDetails(true);
    } else if (action === "collapse-tools") {
      setToolDetails(false);
    }
  });
}
