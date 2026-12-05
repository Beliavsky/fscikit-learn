program reference_sparse_model_matrix_driver
 use sklearn_common,only:dp
 use sklearn_model_selection_features,only:select_from_model
 use sklearn_linear_model,only:linear_regression,ridge
 use sklearn_sparse,only:csr_matrix
 use sklearn_csc,only:csc_matrix,csc_from_csr
 use sklearn_feature_extraction,only:feature_string
 implicit none
 type(select_from_model)::m
 class(*),allocatable::base,prototype
 type(csc_matrix)::x,back
 type(csr_matrix)::rows,z
 type(feature_string),allocatable::names(:),chosen(:)
 real(dp),allocatable::y(:,:),weights(:),dense(:,:),coefs(:,:),bias(:),scores(:)
 integer,allocatable::indices(:),before(:),after(:)
 logical,allocatable::mask(:)
 integer::u,v,storage,kind,weighted,mode,int_targets,n,t,p,ns,i
 real(dp)::order
 character(1024)::path
 call get_command_argument(1,path);open(newunit=u,file=trim(path),status='old')
 call get_command_argument(2,path);open(newunit=v,file=trim(path),status='replace')
 read(u,*)storage,kind,weighted,mode,int_targets,order
 read(u,*)n,t;allocate(y(n,t));read(u,*)y
 read(u,*)n;allocate(weights(n));read(u,*)weights
 read(u,*)x%n_rows,x%n_cols,n,p;allocate(x%indptr(p),x%indices(n),x%data(n))
 read(u,*)x%indptr;read(u,*)x%indices;read(u,*)x%data
 rows%n_rows=x%n_rows;rows%n_cols=x%n_cols;rows%indptr=x%indptr;rows%indices=x%indices;rows%data=x%data
 if(storage==0)dense=x%to_dense()
 if(kind==0)then;allocate(linear_regression::base)
 else
  allocate(ridge::base)
  select type(base)
  type is(ridge)
   base%solver='lsqr';base%tol=1.e-10_dp;base%alpha=.5_dp
   allocate(base%alpha_per_target(t));base%alpha_per_target=.5_dp
   if(t>1)base%alpha_per_target(t)=2
  end select
 end if
 allocate(names(x%n_cols));do i=1,size(names);names(i)%text='f'//achar(64+i);end do
 call random_seed(size=ns);allocate(before(ns),after(ns));call random_seed(get=before)
 m%norm_order=order
 if(mode>0)then
  call fit_model(base);allocate(prototype,source=m%estimator_)
 else;allocate(prototype,source=base);end if
 m%prefit=mode==2;call fit_model(prototype)
 select type(model=>m%estimator_)
 class is(linear_regression);coefs=model%coef_matrix_;bias=model%intercepts_
 end select
 call emit('coefficients',reshape(transpose(coefs),[size(coefs)]));call emit('bias',bias)
 call emit('scores',m%feature_importances());call emit('threshold',[m%threshold_value()])
 mask=m%get_support();indices=m%get_support_indices();call emit('mask',real(merge(1,0,mask),dp));call emit('indices',real(indices,dp))
 chosen=m%get_feature_names_out(names);call emit('names',real(indices,dp))
 do i=1,size(chosen)
  if(chosen(i)%text/=names(indices(i))%text)error stop 'feature names mismatch'
 end do
 if(storage==0)then
  block
   real(dp),allocatable::selected(:,:),inverse(:,:)
   selected=m%transform(dense);call emit_dense('selected',selected)
   if(count(mask)>0)then;inverse=m%inverse_transform(selected);call emit_dense('inverse',inverse)
   else;call empty_inverse();end if
  end block
 else
  if(storage==1)then;z=m%transform(rows)
  else;z=m%transform(x);end if
  call emit_csr('selected',z)
  if(count(mask)>0)then;back=m%inverse_transform(z);call emit_csc('inverse',back)
  else;call empty_inverse();end if
 end if
 call emit_csc('input',x);call random_seed(get=after);call emit('preserved',real([merge(1,0,all(before==after))],dp))
contains
 subroutine fit_model(model)
  class(*),intent(in)::model
  if(storage==0)then
   if(int_targets/=0)then
    if(weighted/=0)then;call m%fit(dense,int(y),model,names,weights)
    else;call m%fit(dense,int(y),model,names);end if
   else
    if(weighted/=0)then;call m%fit(dense,y,model,names,weights)
    else;call m%fit(dense,y,model,names);end if
   end if
  else if(storage==1)then
   if(int_targets/=0)then
    if(weighted/=0)then;call m%fit(rows,int(y),model,names,weights)
    else;call m%fit(rows,int(y),model,names);end if
   else
    if(weighted/=0)then;call m%fit(rows,y,model,names,weights)
    else;call m%fit(rows,y,model,names);end if
   end if
  else
   if(int_targets/=0)then
    if(weighted/=0)then;call m%fit(x,int(y),model,names,weights)
    else;call m%fit(x,int(y),model,names);end if
   else
    if(weighted/=0)then;call m%fit(x,y,model,names,weights)
    else;call m%fit(x,y,model,names);end if
   end if
  end if
 end subroutine
 subroutine empty_inverse()
  call emit('inverse_shape',[real(dp)::]);call emit('inverse_ptr',[real(dp)::])
  call emit('inverse_idx',[real(dp)::]);call emit('inverse_data',[real(dp)::])
 end subroutine
 subroutine emit_dense(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:,:)
  call emit(name//'_shape',real(shape(a),dp));call emit(name//'_ptr',[real(dp)::]);call emit(name//'_idx',[real(dp)::])
  call emit(name//'_data',reshape(transpose(a),[size(a)]))
 end subroutine
 subroutine emit(name,a)
  character(*),intent(in)::name
  real(dp),intent(in)::a(:)
  write(v,*)name,size(a);write(v,'(*(es25.16e3,1x))')a
 end subroutine
 subroutine emit_csr(name,a)
  character(*),intent(in)::name
  type(csr_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
 subroutine emit_csc(name,a)
  character(*),intent(in)::name
  type(csc_matrix),intent(in)::a
  call emit(name//'_shape',real([a%n_rows,a%n_cols],dp));call emit(name//'_ptr',real(a%indptr,dp))
  call emit(name//'_idx',real(a%indices,dp));call emit(name//'_data',a%data)
 end subroutine
end program
