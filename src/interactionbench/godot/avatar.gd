extends Node3D
## Pose a skinned humanoid avatar from one actor's recorded body poses.
##
## A rig file (`interactionbench.avatar-rig.v1`) names the avatar GLB, the actor's rest
## body frames, and which body drives which avatar bone. For each mapped bone:
##   W = D * A * W_rest
## where D is the body's rotation from its rest frame, A turns the avatar bone's rest
## frame into the body's rest segment frame, and W_rest is the bone's world rest
## rotation. Unmapped bones keep their rest rotation relative to their parent. The
## avatar is scaled to the actor's hip-to-ankle length and anchored at the hip midpoint.

var skeleton: Skeleton3D
var rig: Dictionary = {}
var error := ""
var scale_factor := 1.0
var segments: Array = []
var bone_order: Array[int] = []
var mapped: Dictionary = {}
var anchor_world := Vector3.ZERO
var _rest_rotation: Dictionary = {}
var _rest_position: Dictionary = {}
var _bone_world: Dictionary = {}


static func mj_vector(value: Array) -> Vector3:
	return Vector3(value[0], value[2], -value[1])


static func mj_quaternion(wxyz: Array) -> Quaternion:
	return Quaternion(wxyz[1], wxyz[3], -wxyz[2], wxyz[0]).normalized()


func setup(rig_path: String) -> bool:
	var json := JSON.new()
	if not FileAccess.file_exists(rig_path):
		error = "avatar rig unavailable: %s" % rig_path
		return false
	if json.parse(FileAccess.get_file_as_string(rig_path)) != OK or not json.data is Dictionary:
		error = "avatar rig is not valid JSON: %s" % rig_path
		return false
	rig = json.data
	if rig.get("schema") != "interactionbench.avatar-rig.v1":
		error = "unsupported avatar rig schema in %s" % rig_path
		return false
	if not _check_structure():
		return false
	var glb := rig_path.get_base_dir().path_join(str(rig.get("glb", "")))
	if not FileAccess.file_exists(glb):
		error = "avatar mesh unavailable: %s" % glb
		return false
	var document := GLTFDocument.new()
	var state := GLTFState.new()
	var loaded := document.append_from_buffer(FileAccess.get_file_as_bytes(glb), "", state)
	var scene: Node = document.generate_scene(state) if loaded == OK else null
	if scene == null:
		error = "avatar mesh could not be loaded: %s (error %d)" % [glb, loaded]
		return false
	add_child(scene)
	var skeletons := scene.find_children("*", "Skeleton3D", true, false)
	if skeletons.size() != 1:
		error = "avatar mesh needs exactly one skeleton: %s" % glb
		return false
	skeleton = skeletons[0]
	if not _check_bones():
		return false
	_order_bones()
	var source_leg := _rest_distance(rig.scale.bodies)
	var avatar_leg := _bone_distance(rig.scale.bones)
	if source_leg <= 0.0 or avatar_leg <= 0.0:
		error = "avatar rig has a degenerate scale segment"
		return false
	scale_factor = source_leg / avatar_leg
	scale = Vector3.ONE * scale_factor
	_cache_rest()
	_build_segments()
	return error.is_empty()


func _bad_rig(detail: String) -> bool:
	error = "avatar rig " + detail
	return false


static func _numbers(value: Variant, width: int) -> bool:
	if not value is Array or value.size() != width:
		return false
	for item in value:
		if not (item is int or item is float) or not is_finite(float(item)):
			return false
	return true


static func _name(value: Variant) -> bool:
	return value is String and not value.strip_edges().is_empty()


func _check_structure() -> bool:
	if not rig.get("rest") is Dictionary or not rig.get("segments") is Array:
		return _bad_rig("needs a rest object and a segments array")
	if not _name(rig.get("glb")):
		return _bad_rig("needs a nonempty glb filename")
	for body in rig.rest:
		var frame: Variant = rig.rest[body]
		if not _name(body) or not frame is Dictionary:
			return _bad_rig("has an invalid rest frame")
		if not _numbers(frame.get("position"), 3) or not _numbers(frame.get("orientation"), 4):
			return _bad_rig("rest frame for %s needs finite position and WXYZ orientation" % body)
		var norm_squared := 0.0
		for item in frame.orientation:
			norm_squared += float(item) * float(item)
		if abs(sqrt(norm_squared) - 1.0) > 0.000001:
			return _bad_rig("rest orientation for %s must be a unit quaternion" % body)
	for key in ["anchor", "scale", "left"]:
		var pair: Variant = rig.get(key)
		if not pair is Dictionary or not pair.get("bones") is Array or not pair.get("bodies") is Array:
			return _bad_rig("%s needs bones and bodies arrays" % key)
		if pair.bones.size() != 2 or pair.bodies.size() != 2:
			return _bad_rig("%s needs exactly two bones and two bodies" % key)
		for bone in pair.bones:
			if not _name(bone):
				return _bad_rig("%s has an invalid bone name" % key)
		for body in pair.bodies:
			if not _name(body) or not rig.rest.has(body):
				return _bad_rig("%s lacks rest frame for %s" % [key, str(body)])
	if _rest_distance(rig.scale.bodies) <= 0.000000001:
		return _bad_rig("has a degenerate scale segment")
	var left := mj_vector(rig.rest[rig.left.bodies[0]].position) - mj_vector(rig.rest[rig.left.bodies[1]].position)
	if Vector2(left.x, left.z).length() <= 0.000000001:
		return _bad_rig("has a degenerate horizontal left axis")
	var driven := {}
	for item in rig.segments:
		if not item is Dictionary:
			return _bad_rig("segments must contain objects")
		for key in ["bone", "child", "body"]:
			if not _name(item.get(key)):
				return _bad_rig("segment needs a nonempty %s" % key)
		if driven.has(item.bone):
			return _bad_rig("maps bone %s more than once" % item.bone)
		driven[item.bone] = true
		if not rig.rest.has(item.body):
			return _bad_rig("segment lacks rest frame for %s" % item.body)
		if item.get("hint") not in ["left", "up", "forward"]:
			return _bad_rig("segment hint must be left, up or forward")
		var source: Variant = item.get("source")
		var direction := Vector3.ZERO
		if source is Array:
			if source.size() < 2:
				return _bad_rig("segment source needs at least two bodies")
			for body in source:
				if not _name(body) or not rig.rest.has(body):
					return _bad_rig("segment lacks source rest frame for %s" % str(body))
			for body in source.slice(1):
				direction += mj_vector(rig.rest[body].position)
			direction = direction / float(source.size() - 1) - mj_vector(rig.rest[source[0]].position)
		elif source is Dictionary and _numbers(source.get("vector"), 3):
			direction = mj_vector(source.vector)
		else:
			return _bad_rig("segment source needs body names or a finite vector")
		if direction.length() <= 0.000000001:
			return _bad_rig("has a degenerate source segment for %s" % item.bone)
	return true


func _check_bones() -> bool:
	var names: Array = []
	for segment: Dictionary in rig.segments:
		names.append(segment.bone)
		names.append(segment.child)
	for key in ["anchor", "scale", "left"]:
		names.append_array(rig[key].bones)
	for name in names:
		if skeleton.find_bone(name) < 0:
			return _bad_rig("skeleton lacks bone %s" % name)
	for segment: Dictionary in rig.segments:
		if _bone_distance([segment.bone, segment.child]) <= 0.000000001:
			return _bad_rig("has a degenerate avatar segment for %s" % segment.bone)
	var left := _bone_world_rest(skeleton.find_bone(rig.left.bones[0])).origin - _bone_world_rest(skeleton.find_bone(rig.left.bones[1])).origin
	if Vector2(left.x, left.z).length() <= 0.000000001:
		return _bad_rig("avatar has a degenerate horizontal left axis")
	return true


func _order_bones() -> void:
	var pending: Array[int] = []
	for bone in skeleton.get_parentless_bones():
		pending.append(bone)
	while not pending.is_empty():
		var bone: int = pending.pop_front()
		bone_order.append(bone)
		for child in skeleton.get_bone_children(bone):
			pending.append(child)


func _rest_distance(bodies: Array) -> float:
	return mj_vector(rig.rest[bodies[0]].position).distance_to(mj_vector(rig.rest[bodies[1]].position))


func _bone_world_rest(bone: int) -> Transform3D:
	return skeleton.global_transform * skeleton.get_bone_global_rest(bone)


func _bone_distance(bones: Array) -> float:
	var a := _bone_world_rest(skeleton.find_bone(bones[0])).origin
	var b := _bone_world_rest(skeleton.find_bone(bones[1])).origin
	return a.distance_to(b)


func _cache_rest() -> void:
	for bone in bone_order:
		var world := _bone_world_rest(bone)
		_rest_rotation[bone] = world.basis.get_rotation_quaternion()
		_rest_position[bone] = world.origin


static func _frame(direction: Vector3, hint: Vector3, fallback: Vector3) -> Basis:
	var x := direction.normalized()
	var z := x.cross(hint)
	if z.length() < 1e-3:
		z = x.cross(fallback)
	z = z.normalized()
	var y := z.cross(x).normalized()
	return Basis(x, y, z)


func _axes(left: Vector3) -> Dictionary:
	var up := Vector3.UP
	var flat := (left - up * left.dot(up)).normalized()
	return {"left": flat, "up": up, "forward": flat.cross(up)}


func _build_segments() -> void:
	var source_axes := _axes(
		mj_vector(rig.rest[rig.left.bodies[0]].position) - mj_vector(rig.rest[rig.left.bodies[1]].position)
	)
	var avatar_axes := _axes(
		_rest_position[skeleton.find_bone(rig.left.bones[0])]
		- _rest_position[skeleton.find_bone(rig.left.bones[1])]
	)
	for segment: Dictionary in rig.segments:
		var bone := skeleton.find_bone(segment.bone)
		var child := skeleton.find_bone(segment.child)
		if not rig.rest.has(segment.body):
			error = "avatar rig lacks rest frame for %s" % segment.body
			return
		var source: Vector3
		if segment.source is Array:
			var start := mj_vector(rig.rest[segment.source[0]].position)
			var end := Vector3.ZERO
			for body in segment.source.slice(1):
				end += mj_vector(rig.rest[body].position)
			source = end / float(segment.source.size() - 1) - start
		else:
			source = mj_vector(segment.source.vector)
		var avatar: Vector3 = _rest_position[child] - _rest_position[bone]
		var hint := str(segment.hint)
		var fallback := "up" if hint != "up" else "forward"
		var source_frame := _frame(source, source_axes[hint], source_axes[fallback])
		var avatar_frame := _frame(avatar, avatar_axes[hint], avatar_axes[fallback])
		var alignment := (source_frame * avatar_frame.transposed()).get_rotation_quaternion()
		var body_rest := mj_quaternion(rig.rest[segment.body].orientation)
		mapped[bone] = {
			"body": segment.body,
			"alignment": alignment,
			"body_rest_inverse": body_rest.inverse(),
			"segment": segment,
			"child": child,
		}
		segments.append(segment)


func update(poses: Dictionary) -> void:
	if skeleton == null or not error.is_empty():
		return
	var skeleton_rotation := skeleton.global_transform.basis.get_rotation_quaternion()
	var skeleton_inverse := skeleton_rotation.inverse()
	var global_pose: Dictionary = {}
	for bone in bone_order:
		var parent := skeleton.get_bone_parent(bone)
		var parent_pose: Transform3D = Transform3D.IDENTITY if parent < 0 else global_pose[parent]
		var parent_rotation: Quaternion = parent_pose.basis.get_rotation_quaternion()
		var local: Quaternion = skeleton.get_bone_rest(bone).basis.get_rotation_quaternion()
		if mapped.has(bone):
			var entry: Dictionary = mapped[bone]
			var pose: Variant = poses.get(entry.body)
			if pose is Array and pose.size() == 7:
				var body := mj_quaternion(pose.slice(3))
				var delta: Quaternion = body * entry.body_rest_inverse
				var world: Quaternion = delta * entry.alignment * _rest_rotation[bone]
				local = parent_rotation.inverse() * (skeleton_inverse * world)
		skeleton.set_bone_pose_rotation(bone, local)
		var local_basis := Basis(local).scaled(skeleton.get_bone_pose_scale(bone))
		global_pose[bone] = parent_pose * Transform3D(local_basis, skeleton.get_bone_pose_position(bone))
	for bone in bone_order:
		_bone_world[bone] = skeleton.global_transform * (global_pose[bone] as Transform3D)
	var bodies: Array = rig.anchor.bodies
	if poses.has(bodies[0]) and poses.has(bodies[1]):
		var target := (mj_vector(poses[bodies[0]]) + mj_vector(poses[bodies[1]])) * 0.5
		var bones: Array = rig.anchor.bones
		var current: Vector3 = (
			(_bone_world[skeleton.find_bone(bones[0])] as Transform3D).origin
			+ (_bone_world[skeleton.find_bone(bones[1])] as Transform3D).origin
		) * 0.5
		var shift := target - current
		global_position += shift
		for bone in bone_order:
			var moved: Transform3D = _bone_world[bone]
			moved.origin += shift
			_bone_world[bone] = moved
		anchor_world = target


func segment_errors(poses: Dictionary) -> Dictionary:
	## Angle in degrees between each avatar bone and its source segment in `poses`.
	var errors := {}
	for bone in mapped:
		var segment: Dictionary = mapped[bone].segment
		if not segment.source is Array:
			continue
		var start := mj_vector(poses[segment.source[0]])
		var end := Vector3.ZERO
		for body in segment.source.slice(1):
			end += mj_vector(poses[body])
		var source: Vector3 = end / float(segment.source.size() - 1) - start
		var avatar: Vector3 = (
			(_bone_world[mapped[bone].child] as Transform3D).origin
			- (_bone_world[bone] as Transform3D).origin
		)
		errors[segment.bone] = rad_to_deg(source.angle_to(avatar))
	return errors
