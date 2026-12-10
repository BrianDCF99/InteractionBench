extends Node3D

# Desktop pose viewer for InteractionBench replays and live streams.
#
# Modes
# -----
# Replay: `--source FILE.json`. Play, pause, loop, step, and the timeline act on
# the saved frames only.
# Live: `--source ws://127.0.0.1:PORT`. Frames arrive from the running simulation.
# The replay controls are disabled: the viewer cannot pause or step the simulation.
# After the terminal message the stream may offer the trial's finalized replay file
# (a `replay` message). The viewer then switches to it: the saved frames of the same
# trial, the same scene and actor geometry, with play, pause, seek and loop enabled.
#
# Geometry
# --------
# `--g1-glb PATH` loads one mesh file whose nodes named `BODY__visual*` follow the
# body of that name. The same file serves every actor without its own asset.
# `--actor-glb ACTOR=PATH` gives one actor its own mesh file instead.
# `--actor-avatar ACTOR=RIG.json` renders one actor as a skinned humanoid avatar
# driven by its body poses (see avatar.gd).
# `--geometry-file PATH` loads per-actor primitive shapes (the Salsa export).
# `--markers` renders every body as a sphere marker on purpose.
#
# Movie capture
# -------------
# `--autoplay` starts a replay immediately, `--exit-at-end` quits when it finishes,
# `--follow` keeps the camera on the actors, `--camera DEGREES,METRES[,HEIGHT]` fixes
# the orbit angle, distance, and relative camera height, `--caption TEXT` adds a line
# under the status, and `--no-controls` hides the playback row. Combine them with
# Godot's `--write-movie` to render frames.
# Any body without requested geometry falls back to a marker and a persistent
# warning names the actor, the body count, and the file. Marker fallback is
# never silent unless `--markers` was requested.
#
# Static scenes
# -------------
# A `interactionbench.replay.v2` file and every `interactionbench.live.v2` stream
# carry an `interactionbench.scene.v1` document. Live streams send it before the
# first frame. Replay v1 files and live scenes that are null keep the built-in
# world. The physical part's collision proxies are drawn unless the visual part
# hides them; the visual part sets background, lights, floor appearance,
# visual-only shapes, and GLB/glTF assets. Every asset's sha256 is checked before
# it is loaded as glTF data (no scripts run). If a requested scene cannot be
# built, the world is cleared, no frames are drawn, and `scene_error` explains
# why; the viewer never falls back to the built-in world.
#
# Every Z-up world coordinate becomes Godot's Y-up frame through
# C: (x, y, z) -> (x, z, -y). Poses and placed shapes use C*T*C^-1. A Y-up asset
# (standard glTF) uses C*T*C^-1 and a Z-up asset uses C*T, so no axis is
# converted twice and the floor stays at height zero.

const PALETTE := [Color("#579dea"), Color("#ed9961"), Color("#55bd96"), Color("#b991ec")]
const FRAME_LAYOUT := "xyz_qw_qx_qy_qz"
const REPLAY_SCHEMA := "interactionbench.replay.v1"
const SCENE_REPLAY_SCHEMA := "interactionbench.replay.v2"
const LIVE_SCHEMA := "interactionbench.live.v2"
const SCENE_SCHEMA := "interactionbench.scene.v1"
const PROXY_COLOR := Color(0.6, 0.64, 0.72, 0.6)
const ZUP_TO_GODOT := Basis(Vector3(1, 0, 0), Vector3(0, 0, -1), Vector3(0, 1, 0))

var location := ""
var mesh_file := ""
var geometry_file := ""
var markers_requested := false
var actor_meshes: Dictionary = {}
var actor_rigs: Dictionary = {}
var avatars: Dictionary = {}
var autoplay := false
var exit_at_end := false
var follow := false
var fixed_camera := false
var file_geometry: Dictionary = {}
var frames: Array = []
var actor_bodies: Dictionary = {}
var degraded: Array[String] = []
var mode := "idle"
var last_tick := -1
var index := 0
var playhead := 0.0
var playing := false
var socket: WebSocketPeer
var retry_at := 0.0
var live_run := ""
var terminal := false
var status: Label
var warning: Label
var play: Button
var loop: CheckButton
var timeline: HSlider
var camera: Camera3D
var focus := Vector3(0, 0.7, 0)
var angle := 0.55
var distance := 4.5
var height := 0.48
var row: HBoxContainer
var caption: Label
var world_root: Node3D
var scene_ready := false
var scene_error := ""
var scene_identity := ""
var scene_nodes: Dictionary = {}
var live_done := false
var handoff_replay := ""


func _ready() -> void:
	world_root = Node3D.new()
	world_root.name = "World"
	add_child(world_root)
	_add_default_world(world_root)
	_make_camera()
	_make_controls()
	var args := OS.get_cmdline_user_args()
	if args.size() < 2 or args[0] != "--source":
		_set_status("Pass --source with a replay file or local WebSocket URL.")
		return
	location = args[1]
	var rest := args.slice(2)
	while rest.size() > 0:
		var option: String = rest[0]
		if option == "--markers":
			markers_requested = true
			rest = rest.slice(1)
		elif option in ["--autoplay", "--exit-at-end", "--follow", "--no-controls"]:
			autoplay = autoplay or option == "--autoplay"
			exit_at_end = exit_at_end or option == "--exit-at-end"
			follow = follow or option == "--follow"
			if option == "--no-controls":
				row.visible = false
			rest = rest.slice(1)
		elif option == "--caption" and rest.size() >= 2:
			caption.text = rest[1]
			caption.visible = true
			rest = rest.slice(2)
		elif option == "--camera" and rest.size() >= 2:
			var parts: PackedStringArray = rest[1].split(",")
			var numeric := Array(parts).all(func(part: String) -> bool: return part.is_valid_float())
			if parts.size() not in [2, 3] or not numeric:
				_set_status("--camera needs DEGREES,METRES[,HEIGHT]")
				location = ""
				return
			angle = deg_to_rad(parts[0].to_float())
			distance = maxf(0.35, parts[1].to_float())
			if parts.size() == 3:
				height = clampf(parts[2].to_float(), -0.9, 3.0)
			fixed_camera = true
			rest = rest.slice(2)
		elif option in ["--actor-glb", "--actor-avatar"] and rest.size() >= 2:
			var pair: PackedStringArray = rest[1].split("=", true, 1)
			if pair.size() != 2 or pair[0].is_empty() or pair[1].is_empty():
				_set_status("%s needs ACTOR=PATH" % option)
				location = ""
				return
			if actor_meshes.has(pair[0]) or actor_rigs.has(pair[0]):
				_set_status("Actor %s already has an asset" % pair[0])
				location = ""
				return
			if option == "--actor-glb":
				actor_meshes[pair[0]] = pair[1]
			else:
				actor_rigs[pair[0]] = pair[1]
			rest = rest.slice(2)
		elif option == "--g1-glb" and rest.size() >= 2:
			mesh_file = rest[1]
			rest = rest.slice(2)
		elif option == "--geometry-file" and rest.size() >= 2:
			geometry_file = rest[1]
			rest = rest.slice(2)
		else:
			_set_status("Unknown or incomplete viewer option: %s" % option)
			location = ""
			return
	var any_asset := not mesh_file.is_empty() or not geometry_file.is_empty()
	any_asset = any_asset or not actor_meshes.is_empty() or not actor_rigs.is_empty()
	if markers_requested and any_asset:
		_set_status("--markers cannot be combined with mesh, avatar, or geometry options.")
		location = ""
		return
	if not geometry_file.is_empty() and not _load_geometry_file(geometry_file):
		location = ""
		return
	if not mesh_file.is_empty() and not FileAccess.file_exists(mesh_file):
		_warn("Mesh file unavailable: %s. Bodies are drawn as markers." % mesh_file)
	for actor in actor_meshes:
		if not FileAccess.file_exists(actor_meshes[actor]):
			_warn("Mesh file for actor %s unavailable: %s." % [actor, actor_meshes[actor]])
	if location.begins_with("ws://127.0.0.1:"):
		mode = "live"
		_set_status("Live   waiting for simulation")
	elif location.contains("://"):
		_set_status("Only local WebSocket URLs are accepted.")
		location = ""
	else:
		mode = "replay"
		_open_replay()


func _warn(text: String) -> void:
	if degraded.has(text):
		return
	degraded.append(text)
	warning.text = "WARNING: " + "\n".join(degraded)
	warning.visible = true
	push_error(text)


func _set_status(text: String) -> void:
	status.text = text


func _load_geometry_file(path: String) -> bool:
	if path.is_empty() or not FileAccess.file_exists(path):
		_set_status("Geometry file unavailable: %s" % path)
		return false
	var file := FileAccess.open(path, FileAccess.READ)
	if file == null:
		_set_status("Geometry file unreadable: %s (error %d)" % [path, FileAccess.get_open_error()])
		return false
	var json := JSON.new()
	if json.parse(file.get_as_text()) != OK:
		_set_status("Geometry file is not valid JSON: %s (line %d: %s)" % [
			path, json.get_error_line(), json.get_error_message()
		])
		return false
	var content: Variant = json.data
	if not content is Dictionary or content.is_empty():
		_set_status("Geometry file must map actor names to body geometry: %s" % path)
		return false
	for actor: Variant in content.values():
		if not actor is Dictionary:
			_set_status("Geometry file actor entries must map body names to shapes: %s" % path)
			return false
		for shapes: Variant in actor.values():
			if not shapes is Array:
				_set_status("Geometry file body entries must be shape arrays: %s" % path)
				return false
	file_geometry = content
	return true


func _header(value: Variant, schema: String) -> bool:
	return (
		value is Dictionary
		and value.get("schema") == schema
		and value.get("coordinates") == "right_handed_z_up_metres"
		and value.get("pose_layout") == FRAME_LAYOUT
	)


func _valid_frame(value: Variant) -> bool:
	if not value is Dictionary or not value.get("actors") is Dictionary:
		return false
	if not _number(value.get("tick")) or not _number(value.get("time_s")):
		return false
	if value.tick < 0 or int(value.tick) != value.tick or value.time_s < 0:
		return false
	for actor: Variant in value.actors.values():
		if not actor is Dictionary:
			return false
		var poses: Variant = actor.get("body_poses")
		if poses == null:
			continue
		if not poses is Dictionary:
			return false
		for pose: Variant in poses.values():
			if not pose is Array or pose.size() != 7 or not pose.all(_number):
				return false
			var norm := Quaternion(pose[4], pose[5], pose[6], pose[3]).length_squared()
			if norm < 1e-12:
				return false
	return true


func _number(value: Variant) -> bool:
	return (value is float or value is int) and is_finite(float(value))


func _open_replay() -> void:
	if not FileAccess.file_exists(location):
		_set_status("Replay file unavailable")
		return
	var content: Variant = JSON.parse_string(FileAccess.get_file_as_string(location))
	if _header(content, REPLAY_SCHEMA):
		_apply_scene(null, null)
	elif _header(content, SCENE_REPLAY_SCHEMA):
		var folder: Variant = content.get("scene_assets")
		if folder != null:
			if not _relative_path(folder):
				_fail_scene("Replay scene_assets must be a relative folder: %s" % str(folder))
				return
			folder = location.get_base_dir().path_join(folder)
		if not _apply_scene(content.get("scene"), folder):
			return
	else:
		_set_status("Unsupported replay file")
		return
	var samples: Variant = content.get("frames")
	if not samples is Array or samples.is_empty():
		_set_status("The replay has no samples")
		return
	var tick_before := -1
	var time_before := -1.0
	for sample: Variant in samples:
		if not _valid_frame(sample) or sample.tick <= tick_before or sample.time_s <= time_before:
			_set_status("Invalid replay sample sequence")
			return
		tick_before = int(sample.tick)
		time_before = float(sample.time_s)
	frames = samples
	var outcome := str(content.get("execution_status", "unknown"))
	if outcome != "completed" and outcome != "terminated":
		_warn("Replay execution status is %s; the saved trial may be incomplete." % outcome)
	timeline.max_value = float(frames.back().time_s)
	play.disabled = frames.size() < 2
	loop.disabled = frames.size() < 2
	timeline.editable = frames.size() > 1
	_seek(float(frames[0].time_s))
	if autoplay and frames.size() > 1:
		_set_playing(true)


func _process(delta: float) -> void:
	if mode == "live" and not live_done:
		_poll_live()
	if not playing:
		return
	var end := float(frames.back().time_s)
	var next := playhead + delta
	if next >= end:
		next = fmod(next, end) if loop.button_pressed and end > 0 else end
		if not loop.button_pressed:
			_set_playing(false)
			if exit_at_end:
				_seek(next)
				get_tree().quit()
				return
	_seek(next)


func _poll_live() -> void:
	if socket == null:
		var now := Time.get_ticks_msec() / 1000.0
		if now < retry_at:
			return
		socket = WebSocketPeer.new()
		retry_at = now + 0.4
		# The /handoff path asks the stream for the trial's saved replay after its terminal message.
		if socket.connect_to_url(location.trim_suffix("/") + "/handoff") != OK:
			socket = null
			return
	socket.poll()
	while socket.get_available_packet_count() > 0:
		var message: Variant = JSON.parse_string(socket.get_packet().get_string_from_utf8())
		if not _header(message, LIVE_SCHEMA):
			continue
		var run := str(message.get("run_id", ""))
		if run.is_empty() or (not live_run.is_empty() and run != live_run):
			continue
		if message.get("type") == "scene":
			live_run = run
			if not scene_error.is_empty():
				continue
			var document: Variant = message.get("scene")
			if scene_ready:
				# A repeated scene announcement must describe the same scene.
				if _scene_identity(document) != scene_identity:
					_fail_scene("The live scene changed after its first announcement")
				continue
			var folder: Variant = message.get("scene_assets")
			if folder != null and not (folder is String and folder.is_absolute_path()):
				_fail_scene("Live scene_assets must be an absolute local folder")
				continue
			if _apply_scene(document, folder):
				_set_status("Live   %s   scene ready, waiting for frames" % run)
		elif message.get("type") == "frame":
			if not scene_ready or not scene_error.is_empty():
				continue
			var sample: Variant = message.get("frame")
			if _valid_frame(sample) and int(sample.tick) > last_tick:
				live_run = run
				_draw_sample(sample)
				_set_status("Live   %s   %.2f s   tick %d" % [run, sample.time_s, last_tick])
		elif message.get("type") == "terminal":
			terminal = true
			var outcome := str(message.get("execution_status", "unknown"))
			_set_status("Live   %s   %s   final tick %s" % [
				run, outcome, message.get("last_verified_tick")
			])
		elif message.get("type") == "replay" and terminal and run == live_run:
			_receive_replay(message)
			return
	if socket.get_ready_state() == WebSocketPeer.STATE_CLOSED:
		socket = null
		if terminal:
			# The stream ended after its terminal message without (more) replay offers.
			live_done = true
		elif not live_run.is_empty():
			terminal = true
			live_done = true
			_set_status("Live   %s   viewer disconnected at tick %d" % [live_run, last_tick])


# Switch from the finished live view to the trial's saved replay. The file must be a
# local absolute path; its scene must be the one the live view announced.
func _receive_replay(message: Dictionary) -> void:
	live_done = true
	if socket != null:
		socket.close()
		socket = null
	var path: Variant = message.get("replay")
	if not path is String or not path.is_absolute_path() or not FileAccess.file_exists(path):
		var reason := str(message.get("reason")) if message.get("reason") != null else "none"
		_set_status(status.text + "   (no saved replay: %s)" % reason)
		return
	if not scene_error.is_empty():
		return
	var live_identity := scene_identity
	mode = "replay"
	location = path
	handoff_replay = path
	_open_replay()
	if frames.is_empty():
		return
	if scene_identity != live_identity:
		frames = []
		_fail_scene("The saved replay's scene differs from the live scene")
		return
	caption.text = (caption.text + "\n" if caption.visible else "") + "Saved replay of run %s" % live_run
	caption.visible = true
	if frames.size() > 1:
		loop.button_pressed = true
		_set_playing(true)


func _seek(time: float) -> void:
	if frames.is_empty():
		return
	playhead = clampf(time, float(frames[0].time_s), float(frames.back().time_s))
	var low := 0
	var high := frames.size()
	while low < high:
		var middle := (low + high) >> 1
		if float(frames[middle].time_s) <= playhead:
			low = middle + 1
		else:
			high = middle
	index = maxi(0, low - 1)
	_draw_sample(frames[index])
	timeline.set_value_no_signal(playhead)
	_set_status("Replay   %.2f / %.2f s   tick %d" % [
		playhead, float(frames.back().time_s), last_tick
	])


func _set_playing(value: bool) -> void:
	if value and index == frames.size() - 1:
		_seek(float(frames[0].time_s))
	playing = value
	play.text = "Pause" if value else "Play"


func _draw_sample(sample: Dictionary) -> void:
	for name: String in sample.actors:
		var poses: Variant = sample.actors[name].get("body_poses")
		if poses == null:
			continue
		if not actor_bodies.has(name):
			actor_bodies[name] = _make_actor(name, poses, file_geometry.get(name, {}))
		if avatars.has(name):
			avatars[name].update(poses)
			continue
		for body: String in poses:
			if not actor_bodies[name].has(body):
				continue
			var p: Array = poses[body]
			var position := Vector3(p[0], p[2], -p[1])
			var rotation := Quaternion(p[4], p[6], -p[5], p[3]).normalized()
			for node: Node3D in actor_bodies[name][body]:
				node.global_transform = Transform3D(Basis(rotation), position)
	if last_tick < 0:
		_frame_view()
	elif follow:
		_follow_actors(sample)
	last_tick = int(sample.tick)


func _follow_actors(sample: Dictionary) -> void:
	var total := Vector3.ZERO
	var count := 0
	for name: String in sample.actors:
		var poses: Variant = sample.actors[name].get("body_poses")
		if not poses is Dictionary:
			continue
		for pose: Array in poses.values():
			total += Vector3(pose[0], pose[2], -pose[1])
			count += 1
	if count > 0:
		focus = focus.lerp(total / count, 0.2)
		_position_camera()


func _make_actor(actor: String, poses: Dictionary, geometry: Variant) -> Dictionary:
	var color: Color = PALETTE[actor_bodies.size() % PALETTE.size()]
	var nodes := {}
	if actor_rigs.has(actor):
		var avatar_script: GDScript = load("res://avatar.gd")
		if avatar_script == null or not avatar_script.can_instantiate():
			_warn("Avatar support failed to load; actor %s is drawn as markers." % actor)
		else:
			var avatar: Node3D = avatar_script.new()
			add_child(avatar)
			if avatar.setup(actor_rigs[actor]):
				avatars[actor] = avatar
				return nodes
			_warn("Avatar for actor %s failed: %s. Bodies are drawn as markers." % [actor, avatar.error])
			avatar.queue_free()
	var actor_mesh: String = actor_meshes.get(actor, mesh_file)
	if not actor_mesh.is_empty() and FileAccess.file_exists(actor_mesh):
		var model := GLTFDocument.new()
		var state := GLTFState.new()
		var loaded := model.append_from_file(actor_mesh, state)
		var scene: Node = model.generate_scene(state) if loaded == OK else null
		if scene == null:
			_warn("Mesh file could not be loaded for actor %s: %s (error %d). Bodies are drawn as markers." % [
				actor, actor_mesh, loaded
			])
		else:
			add_child(scene)
			_collect_meshes(scene, poses, nodes)
	var geometry_requested := not geometry_file.is_empty()
	var has_geometry: bool = geometry is Dictionary and not geometry.is_empty()
	if geometry_requested and not has_geometry and actor_mesh.is_empty():
		_warn("No geometry for actor %s in %s. Bodies are drawn as markers." % [actor, geometry_file])
	var fallback := 0
	for body: String in poses:
		if nodes.has(body):
			continue
		if geometry is Dictionary and geometry.get(body) is Array:
			var link := _make_link(geometry[body], color)
			# An empty shape list marks a body that is deliberately drawn with nothing.
			if link.get_child_count() > 0 or geometry[body].is_empty():
				add_child(link)
				nodes[body] = [link]
				continue
			link.free()
		fallback += 1
		var marker := MeshInstance3D.new()
		var sphere := SphereMesh.new()
		sphere.radius = 0.052
		sphere.height = 0.104
		marker.mesh = sphere
		var material := StandardMaterial3D.new()
		material.albedo_color = color
		marker.material_override = material
		add_child(marker)
		nodes[body] = [marker]
	var requested := not actor_mesh.is_empty() or geometry_requested or actor_rigs.has(actor)
	if fallback > 0 and requested and not markers_requested:
		var source := actor_mesh if not actor_mesh.is_empty() else geometry_file
		if actor_rigs.has(actor):
			source = actor_rigs[actor]
		_warn("Actor %s: %d of %d bodies have no geometry in %s and are drawn as markers." % [
			actor, fallback, poses.size(), source
		])
	return nodes


func _make_link(shapes: Array, color: Color) -> Node3D:
	var link := Node3D.new()
	var material := StandardMaterial3D.new()
	material.albedo_color = color
	for shape: Variant in shapes:
		if not shape is Dictionary:
			continue
		var size: Variant = shape.get("size")
		var pose: Variant = shape.get("pose")
		if not size is Array or not pose is Array or pose.size() != 7:
			continue
		if not size.all(_number) or not pose.all(_number):
			continue
		if not size.all(func(value: float) -> bool: return value > 0.0 and value <= 10.0):
			continue
		var mesh: PrimitiveMesh
		match shape.get("kind"):
			"box":
				if size.size() != 3:
					continue
				var box := BoxMesh.new()
				box.size = Vector3(size[0], size[2], size[1])
				mesh = box
			"sphere":
				if size.size() != 1:
					continue
				var sphere := SphereMesh.new()
				sphere.radius = size[0]
				sphere.height = size[0] * 2.0
				mesh = sphere
			"capsule", "cylinder":
				if size.size() != 2:
					continue
				if shape.kind == "capsule":
					var capsule := CapsuleMesh.new()
					capsule.radius = size[1]
					capsule.height = size[0] + 2.0 * size[1]
					mesh = capsule
				else:
					var cylinder := CylinderMesh.new()
					cylinder.top_radius = size[1]
					cylinder.bottom_radius = size[1]
					cylinder.height = size[0]
					mesh = cylinder
			_:
				continue
		var rotation := Quaternion(pose[4], pose[6], -pose[5], pose[3])
		if rotation.length_squared() < 1e-12:
			continue
		var visual := MeshInstance3D.new()
		visual.mesh = mesh
		visual.material_override = material
		visual.transform = Transform3D(
			Basis(rotation.normalized()), Vector3(pose[0], pose[2], -pose[1])
		)
		link.add_child(visual)
	return link


func _collect_meshes(node: Node, poses: Dictionary, nodes: Dictionary) -> void:
	var name_string := str(node.name)
	var body := name_string.get_slice("__visual", 0)
	if node is MeshInstance3D:
		if name_string.contains("__visual") and poses.has(body):
			if not nodes.has(body):
				nodes[body] = []
			nodes[body].append(node)
		else:
			node.visible = false
	for child: Node in node.get_children():
		_collect_meshes(child, poses, nodes)


func _frame_view() -> void:
	var points: Array[Vector3] = []
	for actor: Dictionary in actor_bodies.values():
		for items: Array in actor.values():
			points.append(items[0].global_position)
	for avatar: Node3D in avatars.values():
		points.append(avatar.anchor_world)
	if points.is_empty():
		return
	var box := AABB(points[0], Vector3.ZERO)
	for point: Vector3 in points:
		box = box.expand(point)
	focus = box.get_center()
	if not fixed_camera:
		distance = maxf(2.7, box.size.length() * 1.55)
	_position_camera()


func _position_camera() -> void:
	var offset := Vector3(sin(angle), height, cos(angle)).normalized() * distance
	camera.look_at_from_position(focus + offset, focus, Vector3.UP)


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion and event.button_mask & MOUSE_BUTTON_MASK_LEFT:
		angle -= event.relative.x * 0.009
		_position_camera()
	elif event is InputEventMouseButton and event.pressed:
		if event.button_index == MOUSE_BUTTON_WHEEL_UP:
			distance = maxf(0.35, distance * 0.88)
		elif event.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			distance *= 1.14
		_position_camera()
	elif event is InputEventKey and event.pressed and not event.echo:
		if event.keycode == KEY_F:
			_frame_view()
		elif not frames.is_empty():
			if event.keycode == KEY_SPACE:
				_set_playing(not playing)
			elif event.keycode == KEY_RIGHT or event.keycode == KEY_LEFT:
				_set_playing(false)
				var direction := 1 if event.keycode == KEY_RIGHT else -1
				_seek(float(frames[clampi(index + direction, 0, frames.size() - 1)].time_s))


func _make_camera() -> void:
	camera = Camera3D.new()
	add_child(camera)
	_position_camera()


# The built-in world, used when no scene is requested.
func _add_default_world(parent: Node3D) -> void:
	parent.add_child(_environment(Color("#192234"), Color("#c1d5f2"), 0.7))
	var sun := DirectionalLight3D.new()
	sun.rotation = Vector3(-0.9, 0.6, 0)
	parent.add_child(sun)
	parent.add_child(_floor(Vector2(50, 50), Color("#344054")))


func _environment(background: Color, ambient: Color, energy: float) -> WorldEnvironment:
	var world := WorldEnvironment.new()
	world.environment = Environment.new()
	world.environment.background_mode = Environment.BG_COLOR
	world.environment.background_color = background
	world.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	world.environment.ambient_light_color = ambient
	world.environment.ambient_light_energy = energy
	return world


func _floor(size: Vector2, color: Color) -> MeshInstance3D:
	var floor_mesh := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = size
	floor_mesh.mesh = plane
	var floor_material := StandardMaterial3D.new()
	floor_material.albedo_color = color
	floor_mesh.material_override = floor_material
	return floor_mesh


# ---------------------------------------------------------------------------
# Static scenes
# ---------------------------------------------------------------------------


func _relative_path(value: Variant) -> bool:
	if not value is String or value.is_empty() or value.is_absolute_path():
		return false
	if value.contains("\\") or value.contains(":"):
		return false
	for part: String in value.split("/"):
		if part.is_empty() or part == "." or part == "..":
			return false
	return true


func _scene_identity(document: Variant) -> String:
	if document == null:
		return "default"
	if not document is Dictionary:
		return "invalid"
	var parts: Array[String] = []
	for part: String in ["physical", "visual"]:
		var record: Variant = document.get(part)
		parts.append(str(record.get("sha256")) if record is Dictionary else "none")
	return "|".join(parts)


# Build the requested world. Returns false, with `scene_error` set, if it fails.
func _apply_scene(document: Variant, assets: Variant) -> bool:
	if document == null:
		scene_identity = "default"
		scene_ready = true
		return true
	var staging := Node3D.new()
	var built: Dictionary = {}
	var problem := _build_scene(document, assets, staging, built)
	if not problem.is_empty():
		staging.free()
		_fail_scene(problem)
		return false
	for child: Node in world_root.get_children():
		world_root.remove_child(child)
		child.queue_free()
	for child: Node in staging.get_children():
		staging.remove_child(child)
		world_root.add_child(child)
	staging.free()
	scene_nodes = built
	scene_identity = _scene_identity(document)
	scene_ready = true
	return true


func _fail_scene(problem: String) -> void:
	scene_error = problem
	scene_ready = false
	for child: Node in world_root.get_children():
		world_root.remove_child(child)
		child.queue_free()
	scene_nodes = {}
	_set_status("Scene failed: " + problem)
	warning.text = "SCENE ERROR: " + problem
	warning.visible = true
	push_error("Scene failed: " + problem)


func _build_scene(document: Variant, assets: Variant, parent: Node3D, built: Dictionary) -> String:
	if not document is Dictionary or document.get("schema") != SCENE_SCHEMA:
		return "Unsupported scene document (expected %s)" % SCENE_SCHEMA
	if document.get("coordinates") != "right_handed_z_up_metres":
		return "Scene coordinates must be right_handed_z_up_metres"
	var parts := {}
	for part: String in ["physical", "visual"]:
		var record: Variant = document.get(part)
		if record == null:
			continue
		if not record is Dictionary or not record.get("scene") is Dictionary:
			return "The %s scene record is malformed" % part
		parts[part] = record.scene
	var visual: Variant = parts.get("visual")
	var show_proxies := true
	if visual == null:
		_add_default_world(parent)
	else:
		var problem := _build_visual(visual, assets, parent, built)
		if not problem.is_empty():
			return problem
		show_proxies = visual.get("physical_proxies") == "shown"
	var physical: Variant = parts.get("physical")
	if physical != null and show_proxies:
		if not physical.get("objects") is Array:
			return "The physical scene has no object list"
		var material := StandardMaterial3D.new()
		material.albedo_color = PROXY_COLOR
		material.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		for item: Variant in physical.objects:
			var node := _placed_shape(item, material)
			if node == null:
				return "Physical object %s is malformed" % str(item.get("id") if item is Dictionary else item)
			node.name = "physical_%s" % item.id
			parent.add_child(node)
			built["physical:" + item.id] = node
	return ""


func _color_of(value: Variant, fallback: String) -> Color:
	if value is String and value.begins_with("#") and Color.html_is_valid(value):
		return Color(value)
	return Color(fallback)


func _build_visual(visual: Dictionary, assets: Variant, parent: Node3D, built: Dictionary) -> String:
	var background: Variant = visual.get("background")
	var ambient: Variant = visual.get("ambient_light")
	var floor_spec: Variant = visual.get("floor")
	if not background is Dictionary or not ambient is Dictionary or not floor_spec is Dictionary:
		return "The visual scene needs background, ambient_light, and floor objects"
	if not _number(ambient.get("energy")):
		return "The visual scene's ambient energy must be a number"
	parent.add_child(_environment(
		_color_of(background.get("color"), "#192234"),
		_color_of(ambient.get("color"), "#c1d5f2"),
		ambient.energy
	))
	if floor_spec.get("visible") == true:
		var size: Variant = floor_spec.get("size_m")
		if not size is Array or size.size() != 2 or not size.all(_number):
			return "The visual floor needs size_m with two numbers"
		parent.add_child(_floor(Vector2(size[0], size[1]), _color_of(floor_spec.get("color"), "#344054")))
	var lights: Variant = visual.get("lights")
	var shapes: Variant = visual.get("shapes")
	var files: Variant = visual.get("assets")
	if not lights is Array or not shapes is Array or not files is Array:
		return "The visual scene needs lights, shapes, and assets lists"
	for light: Variant in lights:
		var node := _light(light)
		if node == null:
			return "Light %s is malformed" % str(light.get("id") if light is Dictionary else light)
		parent.add_child(node)
	for item: Variant in shapes:
		var material := StandardMaterial3D.new()
		material.albedo_color = _color_of(item.get("color") if item is Dictionary else null, "#ffffff")
		var node := _placed_shape(item, material)
		if node == null:
			return "Visual shape %s is malformed" % str(item.get("id") if item is Dictionary else item)
		node.name = "visual_%s" % item.id
		parent.add_child(node)
		built["visual:" + item.id] = node
	for item: Variant in files:
		var problem := _load_asset(item, assets, parent, built)
		if not problem.is_empty():
			return problem
	return ""


func _transform_zup(at: Variant, turn: Variant) -> Variant:
	if not _numbers(at, 3) or not _numbers(turn, 4):
		return null
	var spin := Quaternion(turn[1], turn[3], -turn[2], turn[0])
	if spin.length_squared() < 1e-12:
		return null
	return Transform3D(Basis(spin.normalized()), Vector3(at[0], at[2], -at[1]))


func _numbers(value: Variant, count: int) -> bool:
	return value is Array and value.size() == count and value.all(_number)


func _shape_mesh(shape: Variant) -> PrimitiveMesh:
	if not shape is Dictionary:
		return null
	var kind: Variant = shape.get("kind")
	if kind == "box":
		var half: Variant = shape.get("half_extents")
		if not _numbers(half, 3) or not half.all(func(value: float) -> bool: return value > 0.0):
			return null
		var box := BoxMesh.new()
		box.size = Vector3(half[0], half[2], half[1]) * 2.0
		return box
	var radius: Variant = shape.get("radius")
	if not _number(radius) or radius <= 0.0:
		return null
	if kind == "sphere":
		var sphere := SphereMesh.new()
		sphere.radius = radius
		sphere.height = 2.0 * radius
		return sphere
	var length: Variant = shape.get("half_length")
	if not _number(length) or length <= 0.0:
		return null
	if kind == "capsule":
		var capsule := CapsuleMesh.new()
		capsule.radius = radius
		capsule.height = 2.0 * (length + radius)
		return capsule
	if kind == "cylinder":
		var cylinder := CylinderMesh.new()
		cylinder.top_radius = radius
		cylinder.bottom_radius = radius
		cylinder.height = 2.0 * length
		return cylinder
	return null


# A primitive whose local +Z axis is the Z-up shape axis, placed with C*T*C^-1.
func _placed_shape(item: Variant, material: Material) -> MeshInstance3D:
	if not item is Dictionary or not item.get("id") is String:
		return null
	var mesh := _shape_mesh(item.get("shape"))
	var placement: Variant = _transform_zup(item.get("position"), item.get("orientation"))
	if mesh == null or placement == null:
		return null
	var node := MeshInstance3D.new()
	node.mesh = mesh
	node.material_override = material
	node.transform = placement
	return node


func _light(spec: Variant) -> Light3D:
	if not spec is Dictionary or not _number(spec.get("energy")):
		return null
	var light: Light3D
	if spec.get("kind") == "directional":
		var d: Variant = spec.get("direction")
		if not _numbers(d, 3):
			return null
		var direction := Vector3(d[0], d[2], -d[1])
		if direction.length_squared() < 1e-12:
			return null
		direction = direction.normalized()
		var up := Vector3.UP if absf(direction.dot(Vector3.UP)) < 0.99 else Vector3.BACK
		light = DirectionalLight3D.new()
		light.basis = Basis.looking_at(direction, up)
	elif spec.get("kind") == "omni":
		var p: Variant = spec.get("position")
		if not _numbers(p, 3) or not _number(spec.get("range_m")):
			return null
		var omni := OmniLight3D.new()
		omni.omni_range = spec.range_m
		omni.position = Vector3(p[0], p[2], -p[1])
		light = omni
	else:
		return null
	light.light_color = _color_of(spec.get("color"), "#ffffff")
	light.light_energy = spec.energy
	light.shadow_enabled = spec.get("shadows") == true
	return light


# Verify the asset's sha256, load it as glTF data, and place it with the axis change
# its native up axis needs.
func _load_asset(item: Variant, assets: Variant, parent: Node3D, built: Dictionary) -> String:
	if not item is Dictionary or not item.get("id") is String or not _relative_path(item.get("file")):
		return "A scene asset entry is malformed"
	var label := "Scene asset %s (%s)" % [item.id, item.file]
	if not assets is String or assets.is_empty():
		return "%s has no asset folder" % label
	var path: String = assets.path_join(item.file)
	if not FileAccess.file_exists(path):
		return "%s is missing: %s" % [label, path]
	var digest := FileAccess.get_sha256(path)
	if digest.is_empty() or digest != str(item.get("sha256")):
		return "%s is corrupt: sha256 %s differs from %s" % [label, digest, item.get("sha256")]
	var stretch: Variant = item.get("scale")
	var placement: Variant = _transform_zup(item.get("position"), item.get("orientation"))
	var axis: Variant = item.get("up_axis")
	if placement == null or not _numbers(stretch, 3) or not (axis == "y" or axis == "z"):
		return "%s has an invalid placement" % label
	var document := GLTFDocument.new()
	var state := GLTFState.new()
	var loaded := document.append_from_file(path, state)
	var root: Node = document.generate_scene(state) if loaded == OK else null
	if root == null or not root is Node3D:
		if root != null:
			root.free()
		return "%s could not be loaded as glTF (error %d)" % [label, loaded]
	# C*R*C^-1 times the scale in Godot axes; a Z-up asset also needs C on its native axes.
	var frame: Basis = placement.basis * Basis.from_scale(Vector3(stretch[0], stretch[2], stretch[1]))
	if axis == "z":
		frame = frame * ZUP_TO_GODOT
	var holder := Node3D.new()
	holder.name = "asset_%s" % item.id
	holder.transform = Transform3D(frame, placement.origin)
	holder.add_child(root)
	parent.add_child(holder)
	built["asset:" + item.id] = holder
	return ""


func _make_controls() -> void:
	var overlay := CanvasLayer.new()
	add_child(overlay)
	var panel := VBoxContainer.new()
	panel.set_anchors_and_offsets_preset(Control.PRESET_TOP_WIDE, Control.PRESET_MODE_MINSIZE, 16)
	overlay.add_child(panel)
	status = Label.new()
	status.text = "InteractionBench"
	panel.add_child(status)
	caption = Label.new()
	caption.visible = false
	panel.add_child(caption)
	warning = Label.new()
	warning.visible = false
	warning.add_theme_color_override("font_color", Color("#ff7b72"))
	panel.add_child(warning)
	row = HBoxContainer.new()
	panel.add_child(row)
	play = Button.new()
	play.text = "Play"
	play.disabled = true
	play.tooltip_text = "Replay only: the viewer never pauses a live simulation"
	play.pressed.connect(func() -> void: _set_playing(not playing))
	row.add_child(play)
	loop = CheckButton.new()
	loop.text = "Loop"
	loop.disabled = true
	row.add_child(loop)
	timeline = HSlider.new()
	timeline.step = 0.0
	timeline.editable = false
	timeline.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	timeline.value_changed.connect(_seek)
	row.add_child(timeline)
