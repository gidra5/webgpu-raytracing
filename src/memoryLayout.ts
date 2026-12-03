import type {
  ArrayDefinition,
  StructDefinition,
  TypeDefinition,
} from 'webgpu-utils';
import type { MemoryLayout } from './gpuMemory';

/** Reflect the same WGSL definitions used for packing and shader generation. */
export function memoryLayout(type: TypeDefinition): MemoryLayout[] {
  if (!('fields' in type)) return [];
  const fields: MemoryLayout[] = [];
  let end = 0;
  for (const [name, field] of Object.entries(
    (type as StructDefinition).fields
  )) {
    if (field.offset > end)
      fields.push({
        name: 'Alignment padding',
        offset: end,
        bytes: field.offset - end,
      });
    const array =
      'elementType' in field.type ? (field.type as ArrayDefinition) : undefined;
    const element = array?.elementType ?? field.type;
    fields.push({
      name,
      type: 'type' in element ? String(element.type) : undefined,
      offset: field.offset,
      bytes: field.type.size,
      count: array?.numElements,
      stride: array ? field.type.size / array.numElements : undefined,
      fields: memoryLayout(element),
    });
    end = field.offset + field.type.size;
  }
  if (type.size > end)
    fields.push({
      name: 'Alignment padding',
      offset: end,
      bytes: type.size - end,
    });
  return fields;
}

export function recordLayout(
  name: string,
  type: TypeDefinition,
  count: number
): MemoryLayout[] {
  return [
    {
      name,
      offset: 0,
      bytes: type.size * count,
      count,
      stride: type.size,
      fields: memoryLayout(type),
    },
  ];
}
