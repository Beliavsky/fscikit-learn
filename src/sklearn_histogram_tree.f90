! Numeric/category-set Newton histogram trees, sklearn 1.6.1 grower/splitting.
! See THIRD_PARTY_NOTICES.md for retained BSD-3-Clause attribution.
module sklearn_histogram_tree
  use sklearn_common, only: dp,require
  use sklearn_histogram_binning, only: histogram_bin_mapper
  use sklearn_pcg64_rng, only: pcg64_random_state
  use sklearn_feature_sets, only: feature_index_set
  use sklearn_ieee_math, only: ieee_difference,ieee_product,ieee_quotient
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use, intrinsic :: iso_fortran_env, only: int16,int64,real32
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan,ieee_value,ieee_positive_inf,ieee_negative_inf
  use, intrinsic :: iso_c_binding, only: c_ptr,c_funptr,c_int,c_double,c_size_t,c_loc,c_funloc,c_f_pointer,c_sizeof
  implicit none
  private
  public :: histogram_tree,histogram_node,grow_histogram_tree,histogram_feature_group,histogram_category_contains
  type, bind(C) :: category_info
    integer(c_int) :: bin
    real(c_double) :: value
  end type
  interface
    subroutine category_qsort(base,n,width,compare) bind(C,name='qsort')
      import c_ptr,c_size_t,c_funptr
      type(c_ptr), value :: base
      integer(c_size_t), value :: n,width
      type(c_funptr), value :: compare
    end subroutine
  end interface
  type :: histogram_feature_group
    integer, allocatable :: features(:)
  end type
  type :: histogram_node
    integer :: feature=0,bin_threshold=0,left=0,right=0,count=0,depth=0
    real(dp) :: value=0,gain=-1,threshold=0
    logical :: missing_go_to_left=.false.,is_categorical=.false.
    integer :: categorical_cardinality=0
    integer(int64) :: left_cat_bits(4)=0,raw_cat_bits(4)=0,partition_cat_bits(4)=0
  end type
  type :: histogram_tree
    type(histogram_node), allocatable :: nodes_(:)
    integer(int64), allocatable :: known_cat_bits_(:,:)
  contains
    procedure :: predict=>tree_predict
    procedure :: apply=>tree_apply
    procedure :: compute_partial_dependence=>tree_partial_dependence
  end type
  type :: node_work
    integer, allocatable :: ids(:),counts(:,:),active_groups(:)
    integer, allocatable :: allowed_features(:)
    real(dp), allocatable :: gradients(:,:),hessians(:,:)
    real(dp) :: g=0,h=0,lower=0,upper=0,gl=0,hl=0,vl=0,vr=0
    integer :: feature=0,cut=0,nleft=0
    logical :: missing_left=.false.,is_categorical=.false.
    integer(int64) :: cat_bits(4)=0
  end type
contains
  logical function histogram_category_contains(bits,category) result(found)
    integer(int64), intent(in) :: bits(4)
    integer, intent(in) :: category
    found=.false.;if(category<0.or.category>255) return
    found=btest(bits(category/64+1),mod(category,64))
  end function
  subroutine set_category(bits,category)
    integer(int64), intent(inout) :: bits(4)
    integer, intent(in) :: category
    bits(category/64+1)=ibset(bits(category/64+1),mod(category,64))
  end subroutine
  integer(c_int) function compare_categories(a,b) bind(C,name='fsklearn_histogram_compare_categories') result(order)
    type(c_ptr), value :: a,b
    type(category_info), pointer :: first,second
    call c_f_pointer(a,first);call c_f_pointer(b,second)
    order=1;if(first%value<second%value) order=-1
  end function
  subroutine evaluate_categories(node,work,mapper,feature,min_leaf,l2)
    type(histogram_node), intent(inout) :: node
    type(node_work), intent(inout) :: work
    type(histogram_bin_mapper), intent(in) :: mapper
    integer, intent(in) :: feature,min_leaf
    real(dp), intent(in) :: l2
    type(category_info), allocatable, target :: info(:)
    real(dp) :: factor,h,gl,hl,gr,hr,vl,vr,gain,best
    integer :: b,used,direction,middle,i,index,nl,nr
    integer(int64) :: bits(4)
    used=0;factor=real(node%count,dp)/work%h
    allocate(info(mapper%n_bins_non_missing_(feature)+1))
    do b=1,mapper%missing_bin_
      if(b>mapper%n_bins_non_missing_(feature).and.b/=mapper%missing_bin_) cycle
      if(b==mapper%missing_bin_.and..not.mapper%has_missing_values_(feature)) cycle
      h=work%hessians(b,feature)
      if(h*factor<10._dp) cycle
      used=used+1;info(used)%bin=b
      info(used)%value=work%gradients(b,feature)/(h+10._dp)
    end do
    if(used<=1) return
    call category_qsort(c_loc(info),int(used,c_size_t),c_sizeof(info(1)),c_funloc(compare_categories))
    best=-1
    do direction=1,2
      middle=(used+1)/2;if(direction==2) middle=middle-1
      gl=0;hl=0;nl=0;bits=0
      do i=1,middle
        index=i;if(direction==2) index=used+1-i
        b=info(index)%bin
        call set_category(bits,b-1)
        gl=gl+work%gradients(b,feature);hl=hl+work%hessians(b,feature);nl=nl+work%counts(b,feature)
        gr=work%g-gl;hr=work%h-hl;nr=node%count-nl
        if(nl<min_leaf.or.hl<1.e-3_dp) cycle
        if(nr<min_leaf.or.hr<1.e-3_dp) exit
        vl=node_value(gl,hl,work%lower,work%upper,l2);vr=node_value(gr,hr,work%lower,work%upper,l2)
        gain=work%g*node%value-gl*vl-gr*vr
        if(gain<=0.or.gain<=best) cycle
        best=gain
        if(gain<=node%gain) cycle
        node%gain=gain;work%feature=feature;work%cut=1;work%is_categorical=.true.;work%cat_bits=bits
        work%missing_left=histogram_category_contains(bits,mapper%missing_bin_-1)
        work%gl=gl;work%hl=hl;work%nleft=nl;work%vl=vl;work%vr=vr
      end do
    end do
  end subroutine
  real(dp) function node_value(g,h,lower,upper,l2) result(value)
    real(dp), intent(in) :: g,h,lower,upper,l2
    value=max(lower,min(upper,-g/(h+l2+1.e-15_dp)))
  end function
  subroutine histogram(work,bins,g,h,nb)
    type(node_work), intent(inout) :: work
    integer(int16), intent(in) :: bins(:,:)
    real(real32), intent(in) :: g(:),h(:)
    integer, intent(in) :: nb
    integer :: i,j,k,b
    allocate(work%gradients(nb,size(bins,2)),work%hessians(nb,size(bins,2)),work%counts(nb,size(bins,2)))
    work%gradients=0;work%hessians=0;work%counts=0
    do j=1,size(bins,2)
      do k=1,size(work%ids)
        i=work%ids(k);b=int(bins(i,j))
        work%gradients(b,j)=work%gradients(b,j)+real(g(i),dp)
        work%hessians(b,j)=work%hessians(b,j)+real(h(i),dp)
        work%counts(b,j)=work%counts(b,j)+1
      end do
    end do
  end subroutine
  subroutine evaluate(node,work,mapper,min_leaf,l2,monotonic,fraction,rng)
    type(histogram_node), intent(inout) :: node
    type(node_work), intent(inout) :: work
    type(histogram_bin_mapper), intent(in) :: mapper
    integer, intent(in) :: min_leaf,monotonic(:)
    real(dp), intent(in) :: l2,fraction
    type(pcg64_random_state), optional, intent(inout) :: rng
    integer, allocatable :: candidates(:)
    logical, allocatable :: selected(:)
    integer :: nallowed,nselected,index
    real(dp) :: gl,hl,gr,hr,vl,vr,gain
    integer :: j,b,nl,nr,direction,first,last,increment
    node%gain=-1
    if(allocated(work%allowed_features)) then
      candidates=work%allowed_features
    else
      candidates=[(j,j=1,mapper%n_features_in_)]
    end if
    nallowed=size(candidates);if(nallowed==0) return
    allocate(selected(nallowed));selected=.true.
    if(fraction<1) then
      call require(present(rng),'histogram feature subsampling requires an RNG')
      nselected=max(1,ceiling(fraction*real(nallowed,dp)))
      selected=.false.;selected(:nselected)=.true.;call rng%shuffle(selected)
    end if
    do index=1,nallowed
      if(.not.selected(index)) cycle
      j=candidates(index)
      if(allocated(mapper%is_categorical_)) then
        if(mapper%is_categorical_(j)) then
          call evaluate_categories(node,work,mapper,j,min_leaf,l2);cycle
        end if
      end if
      do direction=1,2
        if(direction==2.and..not.mapper%has_missing_values_(j)) cycle
        gl=0;hl=0;gr=0;hr=0;nl=0;nr=0
        if(direction==1) then
          first=1;last=mapper%n_bins_non_missing_(j)-1;increment=1
          if(mapper%has_missing_values_(j)) last=last+1
        else
          first=mapper%n_bins_non_missing_(j)-1;last=1;increment=-1
        end if
        do b=first,last,increment
          if(direction==1) then
            gl=gl+work%gradients(b,j);hl=hl+work%hessians(b,j);nl=nl+work%counts(b,j)
            gr=work%g-gl;hr=work%h-hl;nr=node%count-nl
          else
            gr=gr+work%gradients(b+1,j);hr=hr+work%hessians(b+1,j);nr=nr+work%counts(b+1,j)
            gl=work%g-gr;hl=work%h-hr;nl=node%count-nr
          end if
          if(nl<min_leaf.or.nr<min_leaf.or.hl<1.e-3_dp.or.hr<1.e-3_dp) cycle
          vl=node_value(gl,hl,work%lower,work%upper,l2)
          vr=node_value(gr,hr,work%lower,work%upper,l2)
          if(monotonic(j)==1.and.vl>vr.or.monotonic(j)==-1.and.vl<vr) cycle
          gain=work%g*node%value-gl*vl-gr*vr
          if(gain<=0.or.gain<=node%gain) cycle
          node%gain=gain;work%feature=j;work%cut=b;work%missing_left=direction==2;work%is_categorical=.false.
          work%gl=gl;work%hl=hl;work%nleft=nl;work%vl=vl;work%vr=vr
        end do
      end do
    end do
  end subroutine
  subroutine heap_push(heap,n,id,nodes)
    integer, intent(inout) :: heap(:),n
    integer, intent(in) :: id
    type(histogram_node), intent(in) :: nodes(:)
    integer :: pos,parent
    n=n+1;pos=n
    do while(pos>1)
      parent=pos/2
      if(nodes(id)%gain<=nodes(heap(parent))%gain) exit
      heap(pos)=heap(parent);pos=parent
    end do
    heap(pos)=id
  end subroutine
  integer function heap_pop(heap,n,nodes) result(id)
    integer, intent(inout) :: heap(:),n
    type(histogram_node), intent(in) :: nodes(:)
    integer :: last,pos,child,parent
    id=heap(1);last=heap(n);n=n-1
    if(n==0) return
    pos=1;child=2
    do while(child<=n)
      if(child<n) then
        if(.not.(nodes(heap(child))%gain>nodes(heap(child+1))%gain)) child=child+1
      end if
      heap(pos)=heap(child);pos=child;child=2*pos
    end do
    do while(pos>1)
      parent=pos/2
      if(nodes(last)%gain<=nodes(heap(parent))%gain) exit
      heap(pos)=heap(parent);pos=parent
    end do
    heap(pos)=last
  end function
  function grow_histogram_tree(bins,g,h,mapper,min_leaf,max_leaves,max_depth,l2,rate,monotonic, &
    interaction_groups,max_features,rng,interaction_sets) result(tree)
    integer(int16), intent(in) :: bins(:,:)
    real(real32), intent(in) :: g(:),h(:)
    type(histogram_bin_mapper), intent(in) :: mapper
    integer, intent(in) :: min_leaf,max_leaves,max_depth,monotonic(:)
    real(dp), intent(in) :: l2,rate
    real(dp), optional, intent(in) :: max_features
    type(pcg64_random_state), optional, intent(inout) :: rng
    type(histogram_feature_group), optional, intent(in) :: interaction_groups(:)
    type(feature_index_set), optional, target, intent(in) :: interaction_sets(:)
    type(feature_index_set), allocatable, target :: local_sets(:)
    type(feature_index_set), pointer :: sets(:)
    type(feature_index_set) :: allowed
    type(histogram_tree) :: tree
    type(histogram_node), allocatable :: nodes(:)
    type(node_work), allocatable :: work(:)
    integer, allocatable :: heap(:),map(:),allowed_values(:)
    logical, allocatable :: left_mask(:)
    integer :: n,limit,capacity,used,leaves,nheap,id,left,right,small,large,j,k,cut,f,position,first_cat
    real(dp) :: middle,fraction
    logical :: can_left,can_right
    fraction=1;if(present(max_features)) fraction=max_features
    call require(ieee_is_finite(fraction),'histogram max_features must be finite')
    call require(fraction>0.and.fraction<=1,'histogram max_features must be in (0,1]')
    if(fraction<1) call require(present(rng),'histogram feature subsampling requires an RNG')
    if(allocated(mapper%is_categorical_)) then
      call require(.not.any(mapper%is_categorical_.and.(monotonic/=0)), &
        'histogram categorical features cannot have monotonic constraints')
    end if
    n=size(bins,1);limit=max(1,n/min_leaf)
    if(max_leaves>0) limit=min(limit,max_leaves)
    call require(int(limit,int64)*2<huge(1),'histogram tree exceeds integer capacity')
    capacity=2*limit-1;allocate(nodes(capacity),work(capacity),heap(capacity),map(capacity))
    nodes(1)%count=n;work(1)%ids=[(j,j=1,n)]
    if(present(interaction_groups)) then
      if(size(interaction_groups)>0) then
        work(1)%active_groups=[(j,j=1,size(interaction_groups))]
        if(present(interaction_sets)) then
          call require(size(interaction_sets)==size(interaction_groups),'histogram interaction set count mismatch')
          sets=>interaction_sets
        else
          allocate(local_sets(size(interaction_groups)));sets=>local_sets
        end if
        call allowed%clear()
        do j=1,size(interaction_groups)
          call require(allocated(interaction_groups(j)%features),'histogram tree interaction group is unallocated')
          call require(all(interaction_groups(j)%features>=1).and. &
            all(interaction_groups(j)%features<=size(bins,2)),'histogram tree interaction feature out of range')
          if(.not.present(interaction_sets)) then
            do k=1,size(interaction_groups(j)%features)
              call local_sets(j)%add(interaction_groups(j)%features(k)-1)
            end do
          end if
          call allowed%update(sets(j))
        end do
        allowed_values=allowed%values()
        call require(all(allowed_values>=0).and.all(allowed_values<size(bins,2)), &
          'histogram interaction set feature out of range')
        work(1)%allowed_features=allowed_values+1
      end if
    end if
    work(1)%g=sum(real(g,dp));work(1)%h=sum(real(h,dp))
    work(1)%lower=ieee_value(0._dp,ieee_negative_inf);work(1)%upper=ieee_value(0._dp,ieee_positive_inf)
    used=1;leaves=1;nheap=0
    if(int(n,int64)>=2_int64*min_leaf.and.work(1)%h>=1.e-3_dp.and.limit>1) then
      call histogram(work(1),bins,g,h,mapper%missing_bin_)
      call evaluate(nodes(1),work(1),mapper,min_leaf,l2,monotonic,fraction,rng)
      if(nodes(1)%gain>0) call heap_push(heap,nheap,1,nodes)
    end if
    do while(nheap>0.and.leaves<limit)
      id=heap_pop(heap,nheap,nodes);left=used+1;right=used+2;used=right;leaves=leaves+1
      f=work(id)%feature;cut=work(id)%cut
      nodes(id)%feature=f;nodes(id)%bin_threshold=cut;nodes(id)%left=left;nodes(id)%right=right
      nodes(id)%missing_go_to_left=work(id)%missing_left
      nodes(id)%is_categorical=work(id)%is_categorical
      if(work(id)%is_categorical) then
        nodes(id)%left_cat_bits=work(id)%cat_bits;nodes(id)%partition_cat_bits=work(id)%cat_bits
        nodes(id)%categorical_cardinality=mapper%n_bins_non_missing_(f)
        do j=1,mapper%n_bins_non_missing_(f)
          if(histogram_category_contains(work(id)%cat_bits,j-1)) &
            call set_category(nodes(id)%raw_cat_bits,int(mapper%bin_thresholds_(f)%values(j)))
        end do
      end if
      if(.not.mapper%has_missing_values_(f)) &
        nodes(id)%missing_go_to_left=work(id)%nleft>nodes(id)%count-work(id)%nleft
      nodes(id)%threshold=ieee_value(0._dp,ieee_positive_inf)
      if(nodes(id)%is_categorical) then
        if(mapper%n_bins_non_missing_(f)>1) nodes(id)%threshold=0
      else
        if(cut<mapper%n_bins_non_missing_(f)) nodes(id)%threshold=mapper%bin_thresholds_(f)%values(cut)
      end if
      if(allocated(left_mask)) deallocate(left_mask)
      allocate(left_mask(size(work(id)%ids)))
      do j=1,size(left_mask)
        k=int(bins(work(id)%ids(j),f))
        if(nodes(id)%is_categorical) then
          left_mask(j)=histogram_category_contains(work(id)%cat_bits,k-1)
        else
          left_mask(j)=k<=cut
          if(k==mapper%missing_bin_) left_mask(j)=nodes(id)%missing_go_to_left
        end if
      end do
      work(left)%ids=pack(work(id)%ids,left_mask);work(right)%ids=pack(work(id)%ids,.not.left_mask)
      if(allocated(work(id)%active_groups)) then
        call child_interactions(id,left,f)
        work(right)%active_groups=work(left)%active_groups
        work(right)%allowed_features=work(left)%allowed_features
      end if
      nodes(left)%count=size(work(left)%ids);nodes(right)%count=size(work(right)%ids)
      nodes(left)%depth=nodes(id)%depth+1;nodes(right)%depth=nodes(left)%depth
      nodes(left)%value=work(id)%vl;nodes(right)%value=work(id)%vr
      work(left)%g=work(id)%gl;work(left)%h=work(id)%hl
      work(right)%g=work(id)%g-work(id)%gl;work(right)%h=work(id)%h-work(id)%hl
      work(left)%lower=work(id)%lower;work(left)%upper=work(id)%upper
      work(right)%lower=work(id)%lower;work(right)%upper=work(id)%upper
      middle=(nodes(left)%value+nodes(right)%value)*.5_dp
      if(monotonic(f)==1) then
        work(left)%upper=middle;work(right)%lower=middle
      else if(monotonic(f)==-1) then
        work(left)%lower=middle;work(right)%upper=middle
      end if
      can_left=int(nodes(left)%count,int64)>=2_int64*min_leaf
      can_right=int(nodes(right)%count,int64)>=2_int64*min_leaf
      if(max_depth>0) then
        can_left=can_left.and.nodes(left)%depth<max_depth
        can_right=can_right.and.nodes(right)%depth<max_depth
      end if
      if(leaves==limit) then
        can_left=.false.;can_right=.false.
      end if
      if(can_left.or.can_right) then
        small=right;large=left
        if(nodes(left)%count<nodes(right)%count) then
          small=left;large=right
        end if
        call histogram(work(small),bins,g,h,mapper%missing_bin_)
        work(large)%gradients=work(id)%gradients-work(small)%gradients
        work(large)%hessians=work(id)%hessians-work(small)%hessians
        work(large)%counts=work(id)%counts-work(small)%counts
        if(can_left) then
          call evaluate(nodes(left),work(left),mapper,min_leaf,l2,monotonic,fraction,rng)
          if(nodes(left)%gain>0) call heap_push(heap,nheap,left,nodes)
        end if
        if(can_right) then
          call evaluate(nodes(right),work(right),mapper,min_leaf,l2,monotonic,fraction,rng)
          if(nodes(right)%gain>0) call heap_push(heap,nheap,right,nodes)
        end if
      end if
      deallocate(work(id)%ids,work(id)%gradients,work(id)%hessians,work(id)%counts)
    end do
    allocate(tree%nodes_(used));position=0;map=0
    call flatten(1)
    if(allocated(mapper%is_categorical_)) then
      if(any(mapper%is_categorical_)) then
        allocate(tree%known_cat_bits_(4,mapper%n_features_in_));tree%known_cat_bits_=0
        do j=1,mapper%n_features_in_
          if(.not.mapper%is_categorical_(j)) cycle
          do k=1,mapper%n_bins_non_missing_(j)
            call set_category(tree%known_cat_bits_(:,j),int(mapper%bin_thresholds_(j)%values(k)))
          end do
        end do
      end if
    end if
    ! Source's one-category/missing split takes its infinity-threshold branch
    ! before filling bitsets, retaining the default bitset index zero.
    first_cat=0
    do j=1,used
      if(.not.tree%nodes_(j)%is_categorical) cycle
      if(tree%nodes_(j)%categorical_cardinality>1) then
        first_cat=j;exit
      end if
    end do
    do j=1,used
      if(.not.tree%nodes_(j)%is_categorical.or.tree%nodes_(j)%categorical_cardinality/=1) cycle
      tree%nodes_(j)%left_cat_bits=0;tree%nodes_(j)%raw_cat_bits=0
      if(first_cat>0) then
        tree%nodes_(j)%left_cat_bits=tree%nodes_(first_cat)%left_cat_bits
        tree%nodes_(j)%raw_cat_bits=tree%nodes_(first_cat)%raw_cat_bits
      end if
    end do
  contains
    subroutine child_interactions(parent,child,feature)
      integer, intent(in) :: parent,child,feature
      integer :: group,idx,retained(size(work(parent)%active_groups)),number
      type(feature_index_set) :: child_allowed
      number=0
      call child_allowed%clear()
      do idx=1,size(work(parent)%active_groups)
        group=work(parent)%active_groups(idx)
        if(.not.any(interaction_groups(group)%features==feature)) cycle
        number=number+1;retained(number)=group
        call child_allowed%update(sets(group))
      end do
      work(child)%active_groups=retained(:number)
      work(child)%allowed_features=child_allowed%values()+1
    end subroutine
    recursive subroutine flatten(old)
      integer, intent(in) :: old
      integer :: current
      position=position+1;current=position;map(old)=current;tree%nodes_(current)=nodes(old)
      if(nodes(old)%left==0) then
        tree%nodes_(current)%value=nodes(old)%value*rate
      else
        call flatten(nodes(old)%left);tree%nodes_(current)%left=map(nodes(old)%left)
        call flatten(nodes(old)%right);tree%nodes_(current)%right=map(nodes(old)%right)
      end if
    end subroutine
  end function
  subroutine tree_partial_dependence(self,grid,target_features,out)
    class(histogram_tree), intent(in) :: self
    real(dp), intent(in) :: grid(:,:)
    integer, intent(in) :: target_features(:)
    real(dp), intent(inout) :: out(:)
    integer, allocatable :: stack(:)
    real(dp), allocatable :: weights(:)
    integer :: row,top,node,j,column,left,right
    real(dp) :: weight,left_fraction,total_weight
    logical :: go_left
    call require(allocated(self%nodes_),'histogram tree is not fitted')
    call require(size(self%nodes_)>0,'histogram partial dependence tree is empty')
    call require(size(grid,2)==size(target_features),'histogram partial dependence grid width mismatch')
    call require(size(out)==size(grid,1),'histogram partial dependence output length mismatch')
    allocate(stack(size(self%nodes_)),weights(size(self%nodes_)))
    do row=1,size(grid,1)
      top=1;stack(1)=1;weights(1)=1;total_weight=0
      do while(top>0)
        node=stack(top);weight=weights(top);top=top-1
        if(self%nodes_(node)%left==0) then
          out(row)=ieee_difference(out(row),-ieee_product(weight,self%nodes_(node)%value))
          total_weight=ieee_difference(total_weight,-weight)
        else
          column=0
          do j=1,size(target_features)
            if(target_features(j)==self%nodes_(node)%feature) then
              column=j;exit
            end if
          end do
          left=self%nodes_(node)%left;right=self%nodes_(node)%right
          if(column>0) then
            ! Literal sklearn recursion uses the numeric comparison: NaNs go
            ! right, independently of prediction-time missing_go_to_left.
            go_left=.false.
            if(.not.ieee_is_nan(grid(row,column)).and..not.ieee_is_nan(self%nodes_(node)%threshold)) &
              go_left=grid(row,column)<=self%nodes_(node)%threshold
            top=top+1;stack(top)=right;if(go_left) stack(top)=left
            weights(top)=weight
          else
            left_fraction=ieee_quotient(real(self%nodes_(left)%count,dp),real(self%nodes_(node)%count,dp))
            top=top+1;stack(top)=left;weights(top)=ieee_product(weight,left_fraction)
            top=top+1;stack(top)=right;weights(top)=ieee_product(weight,ieee_difference(1._dp,left_fraction))
          end if
        end if
      end do
      call require(ieee_is_finite(total_weight),'histogram partial dependence total weight must be one')
      call require(total_weight>.999_dp.and.total_weight<1.001_dp, &
        'histogram partial dependence total weight must be one')
    end do
  end subroutine
  function tree_apply(self,x,known_cat_bits) result(ids)
    class(histogram_tree), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer(int64), optional, intent(in) :: known_cat_bits(:,:)
    integer :: ids(size(x,1)),i,node,f,category
    logical :: go_left
    call require(allocated(self%nodes_),'histogram tree is not fitted')
    do i=1,size(x,1)
      node=1
      do while(self%nodes_(node)%left/=0)
        f=self%nodes_(node)%feature
        if(ieee_is_nan(x(i,f))) then
          go_left=self%nodes_(node)%missing_go_to_left
        else if(self%nodes_(node)%is_categorical) then
          go_left=self%nodes_(node)%missing_go_to_left
          if(x(i,f)>=0.and.x(i,f)<=255) then
            category=int(x(i,f))
            if(present(known_cat_bits)) then
              if(histogram_category_contains(known_cat_bits(:,f),category)) &
                go_left=histogram_category_contains(self%nodes_(node)%raw_cat_bits,category)
            else
              if(histogram_category_contains(self%known_cat_bits_(:,f),category)) &
                go_left=histogram_category_contains(self%nodes_(node)%raw_cat_bits,category)
            end if
          end if
        else
          go_left=.false.
          if(.not.ieee_is_nan(self%nodes_(node)%threshold)) go_left=x(i,f)<=self%nodes_(node)%threshold
        end if
        if(go_left) then
          node=self%nodes_(node)%left
        else
          node=self%nodes_(node)%right
        end if
      end do
      ids(i)=node
    end do
  end function
  function tree_predict(self,x,known_cat_bits) result(prediction)
    class(histogram_tree), intent(in) :: self
    real(dp), intent(in) :: x(:,:)
    integer(int64), optional, intent(in) :: known_cat_bits(:,:)
    real(dp) :: prediction(size(x,1))
    integer :: ids(size(x,1)),i
    ids=self%apply(x,known_cat_bits)
    do i=1,size(ids)
      prediction(i)=self%nodes_(ids(i))%value
    end do
  end function
end module
