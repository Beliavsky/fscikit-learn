! sklearn 1.6.1 kernel_approximation.py / pipeline.py constructor and storage contracts.
! Original typed dense/CSR composition adapters, MIT; estimator BSD notices are unchanged.
module sklearn_kernel_composition
 use sklearn_common,only:dp,require
 use sklearn_kernel_approximation,only:rbf_sampler,nystroem,additive_chi2_sampler,skewed_chi2_sampler,polynomial_count_sketch
 use sklearn_feature_storage,only:composition_matrix
 use sklearn_feature_extraction,only:feature_string
 use sklearn_parameter_space,only:parameter_value
 use,intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 private
 public::kernel_feature_supported,kernel_feature_fit,kernel_feature_map,kernel_feature_fit_map,kernel_feature_names
 public::reset_kernel_feature,set_kernel_feature_parameter
contains
 logical function kernel_feature_supported(model)result(ok)
  class(*),intent(in)::model
  ok=.true.
  select type(model)
  type is(rbf_sampler)
  type is(nystroem)
  type is(additive_chi2_sampler)
  type is(skewed_chi2_sampler)
  type is(polynomial_count_sketch)
  class default;ok=.false.
  end select
 end function
 subroutine kernel_feature_fit(model,x,names)
  class(*),intent(inout)::model
  type(composition_matrix),intent(in)::x
  type(feature_string),optional,intent(in)::names(:)
  if(present(names))call require(size(names)==x%n_cols(),'input_features length mismatch')
  select type(model)
  type is(rbf_sampler)
   if(allocated(x%dense))then
    call model%fit(x%dense)
   else
    call require(allocated(x%sparse),'kernel feature input storage is unallocated');call model%fit(x%sparse)
   end if
  type is(nystroem)
   if(allocated(x%dense))then
    call model%fit(x%dense)
   else
    call require(allocated(x%sparse),'kernel feature input storage is unallocated');call model%fit(x%sparse)
   end if
  type is(additive_chi2_sampler)
   if(allocated(x%dense))then
    call model%fit(x%dense)
   else
    call require(allocated(x%sparse),'kernel feature input storage is unallocated');call model%fit(x%sparse)
   end if
  type is(skewed_chi2_sampler)
   if(allocated(x%dense))then
    call model%fit(x%dense)
   else
    call require(.false.,'SkewedChi2Sampler requires dense input')
   end if
  type is(polynomial_count_sketch)
   if(allocated(x%dense))then
    call model%fit(x%dense)
   else
    call require(allocated(x%sparse),'kernel feature input storage is unallocated');call model%fit(x%sparse)
   end if
  class default;call require(.false.,'unsupported kernel feature estimator')
  end select
 end subroutine
 function kernel_feature_map(model,x)result(z)
  class(*),intent(in)::model
  type(composition_matrix),intent(in)::x
  type(composition_matrix)::z
  select type(model)
  type is(rbf_sampler)
   if(allocated(x%dense))then
    z%dense=model%transform(x%dense)
   else
    call require(allocated(x%sparse),'kernel feature input storage is unallocated');z%dense=model%transform(x%sparse)
   end if
  type is(nystroem)
   block
    type(nystroem)::working
    ! Direct Nystroem can sort learned CSR Laplacian rows. Composition transforms
    ! are read-only, so isolate that source-style mutation in an owned copy.
    working=model
    if(allocated(x%dense))then
     z%dense=working%transform(x%dense)
    else
     call require(allocated(x%sparse),'kernel feature input storage is unallocated');z%dense=working%transform(x%sparse)
    end if
   end block
  type is(additive_chi2_sampler)
   if(allocated(x%dense))then
    z%dense=model%transform(x%dense)
   else
    call require(allocated(x%sparse),'kernel feature input storage is unallocated');z%sparse=model%transform(x%sparse)
   end if
  type is(skewed_chi2_sampler)
   if(allocated(x%dense))then
    z%dense=model%transform(x%dense)
   else
    call require(.false.,'SkewedChi2Sampler requires dense input')
   end if
  type is(polynomial_count_sketch)
   if(allocated(x%dense))then
    z%dense=model%transform(x%dense)
   else
    call require(allocated(x%sparse),'kernel feature input storage is unallocated');z%dense=model%transform(x%sparse)
   end if
  class default;call require(.false.,'unsupported kernel feature estimator')
  end select
 end function
 function kernel_feature_fit_map(model,x,names)result(z)
  class(*),intent(inout)::model
  type(composition_matrix),intent(in)::x
  type(feature_string),optional,intent(in)::names(:)
  type(composition_matrix)::z
  call kernel_feature_fit(model,x,names);z=kernel_feature_map(model,x)
 end function
 function kernel_feature_names(model,input)result(names)
  class(*),intent(in)::model
  type(feature_string),intent(in)::input(:)
  type(feature_string),allocatable::names(:)
  character(:),allocatable::text(:),supplied(:)
  integer::i,width
  width=1
  do i=1,size(input)
   call require(allocated(input(i)%text),'input feature name is unallocated');width=max(width,len(input(i)%text))
  end do
  allocate(character(width)::supplied(size(input)))
  do i=1,size(input)
   supplied(i)=input(i)%text
  end do
  select type(model)
  type is(rbf_sampler);text=model%get_feature_names_out(supplied)
  type is(nystroem);text=model%get_feature_names_out(supplied)
  type is(additive_chi2_sampler);text=model%get_feature_names_out(supplied)
  type is(skewed_chi2_sampler);text=model%get_feature_names_out(supplied)
  type is(polynomial_count_sketch);text=model%get_feature_names_out(supplied)
  class default;call require(.false.,'unsupported kernel feature estimator')
  end select
  allocate(names(size(text)))
  do i=1,size(text)
   names(i)%text=trim(text(i))
  end do
 end function
 subroutine reset_kernel_feature(model,handled)
  class(*),intent(inout)::model
  logical,intent(out)::handled
  handled=.true.
  select type(model)
  type is(rbf_sampler)
   block
    type(rbf_sampler)::fresh
    fresh%n_components=model%n_components
    fresh%random_state=model%random_state
    fresh%gamma=model%gamma
    fresh%gamma_scale=model%gamma_scale
    model=fresh
   end block
  type is(nystroem)
   block
    type(nystroem)::fresh
    fresh%n_components=model%n_components
    fresh%random_state=model%random_state
    fresh%kernel=model%kernel
    fresh%gamma=model%gamma
    fresh%coef0=model%coef0
    fresh%degree=model%degree
    fresh%kernel_callback=>model%kernel_callback
    model=fresh
   end block
  type is(additive_chi2_sampler)
   block
    type(additive_chi2_sampler)::fresh
    fresh%sample_steps=model%sample_steps
    fresh%sample_interval=model%sample_interval
    model=fresh
   end block
  type is(skewed_chi2_sampler)
   block
    type(skewed_chi2_sampler)::fresh
    fresh%n_components=model%n_components
    fresh%random_state=model%random_state
    fresh%skewedness=model%skewedness
    model=fresh
   end block
  type is(polynomial_count_sketch)
   block
    type(polynomial_count_sketch)::fresh
    fresh%n_components=model%n_components
    fresh%random_state=model%random_state
    fresh%gamma=model%gamma
    fresh%coef0=model%coef0
    fresh%degree=model%degree
    model=fresh
   end block
  class default;handled=.false.
  end select
 end subroutine
 subroutine set_kernel_feature_parameter(model,name,value,handled)
  class(*),intent(inout)::model
  character(*),intent(in)::name
  type(parameter_value),intent(in)::value
  logical,intent(out)::handled
  logical::known
  character(:),allocatable::text
  handled=.true.;known=.true.
  select type(model)
  type is(rbf_sampler)
   select case(name)
   case('n_components')
    model%n_components=value%as_integer()
   case('random_state')
    model%random_state=value%as_integer()
   case('gamma')
    if(value%kind==4)then
     call require(value%as_text()=='scale','RBFSampler gamma text must be scale');model%gamma_scale=.true.
    else
     model%gamma=value%as_real();model%gamma_scale=.false.
    end if
   case default;known=.false.
   end select
  type is(nystroem)
   select case(name)
   case('n_components')
    model%n_components=value%as_integer()
   case('random_state')
    model%random_state=value%as_integer()
   case('kernel')
    text=value%as_text();call require(len_trim(text)<=len(model%kernel),'Nystroem kernel parameter exceeds field width');model%kernel=text
   case('gamma')
    model%gamma=-1
    if(value%kind/=5)then
     model%gamma=value%as_real()
     call require(ieee_is_finite(model%gamma),'Nystroem gamma parameter must be finite')
     call require(model%gamma>=0,'Nystroem gamma parameter must be nonnegative or None')
    end if
   case('coef0')
    model%coef0=1
    if(value%kind/=5)then
     model%coef0=value%as_real()
    end if
   case('degree')
    model%degree=3
    if(value%kind/=5)then
     model%degree=value%as_integer()
    end if
   case default;known=.false.
   end select
  type is(additive_chi2_sampler)
   select case(name)
   case('sample_steps')
    model%sample_steps=value%as_integer()
   case('sample_interval')
    model%sample_interval=-1
    if(value%kind/=5)then
     model%sample_interval=value%as_real();call require(ieee_is_finite(model%sample_interval),'AdditiveChi2 sample_interval parameter must be finite')
     call require(model%sample_interval>=0,'AdditiveChi2 sample_interval parameter must be nonnegative or None')
    end if
   case default;known=.false.
   end select
  type is(skewed_chi2_sampler)
   select case(name)
   case('n_components')
    model%n_components=value%as_integer()
   case('random_state')
    model%random_state=value%as_integer()
   case('skewedness')
    model%skewedness=value%as_real()
   case default;known=.false.
   end select
  type is(polynomial_count_sketch)
   select case(name)
   case('n_components')
    model%n_components=value%as_integer()
   case('random_state')
    model%random_state=value%as_integer()
   case('gamma')
    model%gamma=value%as_real()
   case('coef0')
    model%coef0=value%as_real()
   case('degree')
    model%degree=value%as_real()
   case default;known=.false.
   end select
  class default;handled=.false.
  end select
  if(handled)call require(known,'unknown kernel feature parameter: '//name)
 end subroutine
end module
