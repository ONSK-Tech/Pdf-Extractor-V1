export function pickedFiles(files) {
  return Array.from(files, (file) => ({ file, path: file.name }));
}

export function droppedFiles(transfer) {
  const items = Array.from(transfer.items || []).filter((item) => item.kind === 'file');
  if (!items.length) return pickedFiles(transfer.files);
  return pickedFiles(items
    .filter((item) => !item.webkitGetAsEntry?.()?.isDirectory)
    .map((item) => item.getAsFile())
    .filter(Boolean));
}
