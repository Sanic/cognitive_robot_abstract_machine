/** Read label membership from the exporter's manifest rather than object names. */

// %% Exported semantic data

export class ExportManifest {
  /** Validate references before any scene is displayed. */
  constructor(document) {
    if (document.schema_version !== 2 || !Array.isArray(document.bodies) ||
        !Array.isArray(document.semantic_annotations) || typeof document.scene !== 'string') {
      throw new Error('Expected a WorldMeshExporter schema version 2 manifest.');
    }
    this.scene = document.scene;
    this.bodies = document.bodies;
    this.annotations = new Map(document.semantic_annotations.map(annotation => [annotation.id, annotation]));
    this.bodiesById = new Map(this.bodies.map(body => [body.id, body]));
    this.labels = [...new Set(document.semantic_annotations.map(annotation => annotation.type_name))].sort();
    for (const body of this.bodies) {
      for (const identifier of [...body.direct_semantic_annotation_ids, ...body.context_semantic_annotation_ids]) {
        if (!this.annotations.has(identifier)) throw new Error(`Unknown annotation ${identifier} on ${body.name}.`);
      }
    }
  }

  /** Return the actual annotation instances attached through one relation. */
  annotationsFor(body, relation) {
    const identifiers = relation === 'direct'
      ? body.direct_semantic_annotation_ids : body.context_semantic_annotation_ids;
    return identifiers.map(identifier => this.annotations.get(identifier));
  }

  /** Distinguish direct membership from membership inherited through a whole. */
  relationsFor(body, label) {
    return ['direct', 'context'].filter(relation =>
      this.annotationsFor(body, relation).some(annotation => annotation.type_name === label));
  }

  /** Return each matching body once, including bodies without geometry. */
  matchingBodies(label, direct, context) {
    return this.bodies.filter(body => this.relationsFor(body, label).some(relation =>
      relation === 'direct' ? direct : context));
  }
}
