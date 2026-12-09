/** Inspect exporter scenes locally without changing their semantic annotations. */
import * as THREE from 'three';
import {OrbitControls} from './vendor/OrbitControls.js';
import {GLTFLoader} from './vendor/GLTFLoader.js';
import {ExportManifest} from './model.js';
import {SceneRenderer} from './rendering.js';

// %% Scene and semantic inspection

class WorldInspector {
  /** Keep rendering, selection, and the currently loaded export together. */
  constructor() {
    this.elements = Object.fromEntries([...document.querySelectorAll('[id]')].map(element => [element.id, element]));
    this.manifest = null;
    this.label = null;
    this.selectedBody = null;
    this.meshesByBody = new Map();
    this.model = null;
    this.loadSequence = 0;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#101720');
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.01, 10000);
    this.camera.up.set(0, 0, 1);
    this.renderer = new THREE.WebGLRenderer({antialias: true});
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.sceneRenderer = new SceneRenderer(this.renderer, this.scene, this.camera);
    this.elements.viewport.append(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.grid = new THREE.GridHelper(30, 60, 0x3b5267, 0x243242);
    this.grid.rotation.x = Math.PI / 2;
    this.scene.add(this.grid);
    this.raycaster = new THREE.Raycaster();
    this.raycaster.layers.enableAll();
    this.pointer = new THREE.Vector2();
    this.connectControls();
    new ResizeObserver(() => {
      const {width, height} = this.elements.viewport.getBoundingClientRect();
      this.camera.aspect = width / height;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(width, height);
    }).observe(this.elements.viewport);
    this.renderer.setAnimationLoop(() => {
      this.controls.update();
      this.sceneRenderer.render();
    });
  }

  /** Attach controls once so loading another world cannot duplicate handlers. */
  connectControls() {
    this.elements.folder.addEventListener('change', event => {
      const files = [...event.target.files];
      this.loadFolder(files).catch(error => this.showError(error));
      event.target.value = '';
    });
    this.elements.search.addEventListener('input', () => this.renderLabels());
    for (const identifier of ['direct', 'context', 'isolate', 'opacity']) {
      this.elements[identifier].addEventListener('input', () => this.updateHighlight());
    }
    this.elements.previous.addEventListener('click', () => this.stepLabel(-1));
    this.elements.next.addEventListener('click', () => this.stepLabel(1));
    this.elements.fit.addEventListener('click', () => this.fitBodies(this.matchingBodies()));
    this.elements.reset.addEventListener('click', () => {
      this.elements.isolate.checked = false;
      this.selectBody(null);
      this.fitBodies(this.manifest?.bodies ?? []);
    });
    this.renderer.domElement.addEventListener('pointerdown', event => {
      this.pointerStart = {x: event.clientX, y: event.clientY};
    });
    this.renderer.domElement.addEventListener('pointerup', event => {
      if (event.button !== 0 || !this.pointerStart ||
          Math.hypot(event.clientX - this.pointerStart.x, event.clientY - this.pointerStart.y) > 5) return;
      const rectangle = this.renderer.domElement.getBoundingClientRect();
      this.pointer.set((event.clientX - rectangle.left) / rectangle.width * 2 - 1,
        -(event.clientY - rectangle.top) / rectangle.height * 2 + 1);
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const visible = [...this.meshesByBody.values()].flat().filter(mesh =>
        mesh.visible && mesh.material.opacity > 0);
      const hit = this.raycaster.intersectObjects(visible, false)[0];
      this.selectBody(hit ? this.manifest.bodiesById.get(hit.object.userData.bodyId) : null);
    });
  }

  /** Replace the existing export only after both new files have loaded. */
  async openExport(document, sceneBytes, name) {
    const sequence = ++this.loadSequence;
    this.elements.status.textContent = 'Loading scene…';
    this.elements.status.classList.remove('error');
    const manifest = new ExportManifest(document);
    const gltf = await new GLTFLoader().parseAsync(sceneBytes, '');
    if (sequence !== this.loadSequence) {
      this.disposeModel(gltf.scene);
      return;
    }
    const bodiesByName = new Map(manifest.bodies.map(body => [body.node_name, body]));
    const meshesByBody = new Map();
    // GLTFLoader sanitizes names; parser associations retain exact exported node names.
    gltf.scene.traverse(object => {
      if (!object.isMesh) return;
      let body;
      for (let ancestor = object; ancestor && !body; ancestor = ancestor.parent) {
        const nodeIndex = gltf.parser.associations.get(ancestor)?.nodes;
        const name = nodeIndex === undefined ? ancestor.name : gltf.parser.json.nodes[nodeIndex].name;
        body = bodiesByName.get(name);
      }
      if (!body) throw new Error(`Scene mesh ${object.name} has no matching manifest body.`);
      // The viewer gives each mesh its own material so highlighting cannot bleed between bodies.
      object.userData.originalMaterial = object.material;
      object.material = new THREE.MeshBasicMaterial({color: 0x7e92a8, side: THREE.DoubleSide, toneMapped: false});
      object.userData.bodyId = body.id;
      if (!meshesByBody.has(body.id)) meshesByBody.set(body.id, []);
      meshesByBody.get(body.id).push(object);
    });
    // A hidden parent mesh must not hide a child whose own membership matches.
    const model = new THREE.Group();
    gltf.scene.updateMatrixWorld(true);
    for (const mesh of [...meshesByBody.values()].flat()) model.attach(mesh);
    for (const mesh of [...meshesByBody.values()].flat()) {
      const outline = new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry),
        new THREE.LineBasicMaterial({color: '#142332', toneMapped: false}));
      mesh.add(outline);
      mesh.userData.outline = outline;
    }
    if (this.model) {
      this.scene.remove(this.model);
      this.disposeModel(this.model);
    }
    this.manifest = manifest;
    this.meshesByBody = meshesByBody;
    this.model = model;
    this.scene.add(this.model);
    this.model.updateMatrixWorld(true);
    this.selectedBody = null;
    this.elements.details.hidden = true;
    this.elements.search.value = '';
    this.elements['scene-name'].textContent = `${name} · ${manifest.bodies.length} bodies · ${manifest.annotations.size} annotations`;
    const requestedLabel = new URLSearchParams(window.location.search).get('label');
    this.label = manifest.labels.includes(requestedLabel) ? requestedLabel : manifest.labels[0] ?? null;
    this.renderLabels();
    this.updateHighlight();
    this.fitBodies(manifest.bodies);
  }

  /** Open the selected folder, resolving the scene path from its manifest. */
  async loadFolder(files) {
    const manifests = files.filter(file => file.name === 'manifest.json');
    if (manifests.length !== 1) throw new Error('Choose one export folder containing exactly one manifest.json.');
    const manifestFile = manifests[0];
    const prefix = manifestFile.webkitRelativePath.slice(0, -manifestFile.name.length);
    const document = JSON.parse(await manifestFile.text());
    const sceneFile = files.find(file => file.webkitRelativePath === prefix + document.scene);
    if (!sceneFile) throw new Error(`The folder does not contain ${document.scene}.`);
    await this.openExport(document, await sceneFile.arrayBuffer(), prefix.replace(/\/$/, ''));
  }

  /** Load an export already served beside the viewer, for shareable local URLs. */
  async loadUrl(directory) {
    const base = new URL(directory.endsWith('/') ? directory : directory + '/', window.location.href);
    const manifestResponse = await fetch(new URL('manifest.json', base));
    if (!manifestResponse.ok) throw new Error(`Manifest request failed (${manifestResponse.status}).`);
    const document = await manifestResponse.json();
    const sceneResponse = await fetch(new URL(document.scene, base));
    if (!sceneResponse.ok) throw new Error(`Scene request failed (${sceneResponse.status}).`);
    await this.openExport(document, await sceneResponse.arrayBuffer(), decodeURI(base.pathname.split('/').filter(Boolean).pop()));
  }

  /** Release GPU allocations when another export replaces a world. */
  disposeModel(model) {
    const materials = new Set();
    const textures = new Set();
    model.traverse(object => {
      if (!object.isMesh && !object.isLineSegments) return;
      object.geometry.dispose();
      for (const value of [object.material, object.userData.originalMaterial].flat().filter(Boolean)) {
        materials.add(value);
        for (const property of Object.values(value)) if (property?.isTexture) textures.add(property);
      }
    });
    materials.forEach(material => material.dispose());
    textures.forEach(texture => texture.dispose());
  }

  /** Show a recoverable file or format error without losing the previous world. */
  showError(error) {
    this.elements.status.textContent = error.message;
    this.elements.status.classList.add('error');
  }

  // %% Label navigation

  /** Keep search and next/previous navigation on the same list. */
  visibleLabels() {
    const query = this.elements.search.value.trim().toLocaleLowerCase();
    return this.manifest.labels.filter(label => label.toLocaleLowerCase().includes(query));
  }

  /** Display all semantic types without collapsing distinct classes with similar names. */
  renderLabels() {
    if (!this.manifest) return;
    this.elements.labels.replaceChildren();
    const labels = this.visibleLabels();
    this.elements['label-count'].textContent = `${labels.length} / ${this.manifest.labels.length}`;
    for (const label of labels) {
      const button = document.createElement('button');
      button.className = 'label-button';
      button.setAttribute('role', 'option');
      button.setAttribute('aria-selected', String(label === this.label));
      const name = document.createElement('span');
      name.textContent = label;
      const count = document.createElement('small');
      count.textContent = `${this.manifest.matchingBodies(label, true, false).length} direct`;
      button.append(name, count);
      button.addEventListener('click', () => this.selectLabel(label));
      this.elements.labels.append(button);
    }
    this.elements.previous.disabled = !labels.length;
    this.elements.next.disabled = !labels.length;
  }

  /** Clear a body selection so it cannot be mistaken for the new label's members. */
  selectLabel(label) {
    this.label = label;
    this.selectedBody = null;
    this.elements.details.hidden = true;
    this.renderLabels();
    this.updateHighlight();
    this.elements.labels.querySelector('[aria-selected=true]')?.scrollIntoView({block: 'nearest'});
  }

  /** Move through filtered labels with wraparound. */
  stepLabel(direction) {
    if (!this.manifest) return;
    const labels = this.visibleLabels();
    if (!labels.length) return;
    const current = labels.indexOf(this.label);
    const next = current < 0 ? (direction > 0 ? 0 : labels.length - 1)
      : (current + direction + labels.length) % labels.length;
    this.selectLabel(labels[next]);
  }

  /** Use the two independent membership controls for lists and geometry alike. */
  matchingBodies() {
    return this.manifest?.matchingBodies(this.label, this.elements.direct.checked, this.elements.context.checked) ?? [];
  }

  // %% Membership highlighting and object details

  /** Colour direct and context matches separately, with selection taking precedence. */
  updateHighlight() {
    if (!this.manifest) return;
    this.elements.status.classList.remove('error');
    const matches = this.matchingBodies();
    const identifiers = new Set(matches.map(body => body.id));
    for (const [identifier, meshes] of this.meshesByBody) {
      const body = this.manifest.bodiesById.get(identifier);
      const relations = this.manifest.relationsFor(body, this.label);
      const selected = this.selectedBody?.id === identifier;
      const highlighted = identifiers.has(identifier);
      for (const mesh of meshes) {
        mesh.visible = highlighted || selected || !this.elements.isolate.checked;
        mesh.layers.set(highlighted || selected ? 1 : 0);
        mesh.userData.outline.layers.set(1);
        mesh.userData.outline.visible = highlighted || selected;
        mesh.material.color.set(selected ? '#ff45df' : highlighted
          ? relations.includes('direct') && this.elements.direct.checked ? '#00e5ff' : '#ff9500'
          : '#7e92a8');
        mesh.material.opacity = highlighted || selected ? 1 : Number(this.elements.opacity.value);
        mesh.material.transparent = mesh.material.opacity < 1;
        mesh.material.depthWrite = !mesh.material.transparent;
        mesh.material.needsUpdate = true;
      }
    }
    this.elements['selected-label'].textContent = this.label ?? 'No semantic labels';
    this.elements['direct-count'].textContent = this.manifest.matchingBodies(this.label, true, false).length;
    this.elements['context-count'].textContent = this.manifest.matchingBodies(this.label, false, true).length;
    this.elements['object-count'].textContent = matches.length;
    const withGeometry = matches.filter(body => this.meshesByBody.has(body.id)).length;
    this.elements.status.textContent = `${matches.length} related bodies · ${withGeometry} with geometry. Cyan: direct · Amber: context${this.selectedBody ? ' · Pink: selected object' : ''}`;
    this.elements.objects.replaceChildren();
    for (const body of matches) {
      const button = document.createElement('button');
      button.className = 'object-button';
      button.setAttribute('aria-pressed', String(this.selectedBody?.id === body.id));
      const title = document.createElement('span');
      title.textContent = body.name;
      const membership = document.createElement('small');
      membership.textContent = `${this.manifest.relationsFor(body, this.label).join(' + ')} · body ${body.id}${this.meshesByBody.has(body.id) ? '' : ' · no geometry'}`;
      button.append(title, membership);
      button.addEventListener('click', () => {
        this.selectBody(body);
        this.fitBodies([body]);
      });
      this.elements.objects.append(button);
    }
    if (!matches.length) {
      const empty = document.createElement('p');
      empty.className = 'empty';
      empty.textContent = 'No bodies match these membership controls.';
      this.elements.objects.append(empty);
    }
  }

  /** Inspect the complete label sets of a picked body, including annotation owners. */
  selectBody(body) {
    this.selectedBody = body;
    this.elements.details.replaceChildren();
    this.elements.details.hidden = !body;
    if (body) {
      const close = document.createElement('button');
      close.textContent = '×';
      close.setAttribute('aria-label', 'Clear object selection');
      close.addEventListener('click', () => this.selectBody(null));
      const heading = document.createElement('h2');
      heading.textContent = body.name;
      const identity = document.createElement('p');
      identity.textContent = `Body ${body.id} · ${body.face_count} faces`;
      this.elements.details.append(close, heading, identity);
      for (const relation of ['direct', 'context']) {
        const title = document.createElement('h3');
        title.textContent = relation === 'direct' ? 'Direct annotations' : 'Context from annotated wholes';
        const list = document.createElement('ul');
        const annotations = this.manifest.annotationsFor(body, relation);
        for (const annotation of annotations) {
          const item = document.createElement('li');
          item.textContent = `${annotation.type_name} — ${annotation.name} (annotation ${annotation.id})`;
          list.append(item);
        }
        if (!annotations.length) {
          const item = document.createElement('li');
          item.textContent = 'None';
          list.append(item);
        }
        this.elements.details.append(title, list);
      }
    }
    this.updateHighlight();
  }

  /** Frame world-space mesh bounds with enough room for every camera aspect ratio. */
  fitBodies(bodies) {
    const bounds = new THREE.Box3();
    for (const body of bodies) {
      for (const mesh of this.meshesByBody.get(body.id) ?? []) bounds.expandByObject(mesh);
    }
    if (bounds.isEmpty()) return;
    const center = bounds.getCenter(new THREE.Vector3());
    const radius = Math.max(bounds.getSize(new THREE.Vector3()).length() / 2, 0.05);
    const angle = Math.atan(Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)) * Math.min(1, this.camera.aspect));
    const distance = radius / Math.sin(angle) * 1.2;
    const direction = this.camera.position.clone().sub(this.controls.target);
    if (direction.lengthSq() < 0.01) direction.set(1, -1.4, 1.1);
    this.controls.target.copy(center);
    this.camera.position.copy(center).addScaledVector(direction.normalize(), distance);
    this.camera.near = Math.max(distance / 10000, 0.001);
    this.camera.far = Math.max(distance * 100, 1000);
    this.camera.updateProjectionMatrix();
    this.controls.update();
  }
}

// %% Startup

const inspector = new WorldInspector();
const exportDirectory = new URLSearchParams(window.location.search).get('export');
if (exportDirectory) inspector.loadUrl(exportDirectory).catch(error => inspector.showError(error));
