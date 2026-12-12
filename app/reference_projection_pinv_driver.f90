program reference_projection_pinv_driver
 use sklearn_common,only:dp,require
 use sklearn_projection_pinv,only:projection_pseudoinverse
 use sklearn_random_projection,only:gaussian_random_projection,sparse_random_projection
 use sklearn_sparse,only:csr_matrix,csr_from_dense
 use,intrinsic::iso_fortran_env,only:int64
 use,intrinsic::ieee_exceptions
 implicit none
 type(gaussian_random_projection)::model
 type(sparse_random_projection)::sparse
 type(csr_matrix)::latent
 real(dp),allocatable::a(:,:),z(:,:),inverse(:,:),back(:,:),old(:,:)
 integer::m,n,rows,kind,storage,cache,unit
 logical::flags(size(ieee_all)),after(size(ieee_all)),modes(size(ieee_all)),after_modes(size(ieee_all))
 character(512)::path
 call get_command_argument(1,path);open(newunit=unit,file=trim(path),status='old')
 read(unit,*)m,n,rows,kind,storage,cache
 allocate(a(m,n),z(rows,m));read(unit,*)a;read(unit,*)z;close(unit);old=a
 call ieee_get_flag(ieee_all,flags);call ieee_get_halting_mode(ieee_all,modes)
 inverse=projection_pseudoinverse(a)
 call ieee_get_flag(ieee_all,after);call ieee_get_halting_mode(ieee_all,after_modes)
 call require(all(flags.eqv.after).and.all(modes.eqv.after_modes),'projection pinv IEEE state changed')
 call require(all(transfer(a,[0_int64],size(a))==transfer(old,[0_int64],size(old))),'projection components changed')
 if(kind==0)then
  model%components_=a;model%n_components_=m;model%n_features_in_=n;model%compute_inverse_components=cache/=0
  if(cache/=0)model%inverse_components_=inverse
  if(cache==2)then
   model%compute_inverse_components=.false.;model%components_=2*model%components_
  end if
  if(storage==1)then
   latent=csr_from_dense(z);back=model%inverse_transform(latent)
  else
   back=model%inverse_transform(z)
  end if
 else
  sparse%store_sparse_components=storage==1
  if(storage==1)then
   sparse%components_csr_=csr_from_dense(a)
  else
   sparse%components_=a
  end if
  sparse%n_components_=m;sparse%n_features_in_=n;sparse%compute_inverse_components=cache/=0
  if(cache/=0)sparse%inverse_components_=inverse
  if(cache==2)then
   sparse%compute_inverse_components=.false.
   if(storage==1)then
    sparse%components_csr_%data=2*sparse%components_csr_%data
   else
    sparse%components_=2*sparse%components_
   end if
  end if
  back=sparse%inverse_transform(z)
 end if
 write(*,'(*(es25.16e3,1x))')inverse
 write(*,'(*(es25.16e3,1x))')back
end program
